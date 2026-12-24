"""对局限制、结算识别与自动匹配入口；不调用游戏或真实键鼠。"""
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from core.bp import parse_bp
from core.damage import DamageGate, HistoryPageMissing, HistoryScrollRequired, parse_damage, read_match_history
from core.display import ClientArea, screen_point
from core.lobby import LobbyTabs
from logic.bot import PUBGSmartMarkerV9


class DamageTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(root) / 'history.json'
        self.gate = DamageGate(self.path)
        self.enterContext(patch('builtins.print'))

    def play(self, *values):
        self.gate.begin()
        for value in values:
            self.gate.observe(value)
        return self.gate.finish()

    def test_five_misses_block_until_positive_review_even_after_restart(self):
        for value in (0, None, None, 0):
            self.assertTrue(self.play(value))
        self.assertFalse(self.play(0))
        gate = DamageGate(self.path)
        self.assertTrue(gate.state.blocked)
        self.assertEqual(gate.state.rounds, (0, None, None, 0, 0))
        with self.assertRaises(RuntimeError):
            gate.begin()
        for wrong in (None, 0, -1, True, '43', 99999):
            self.assertFalse(gate.review(wrong))
        self.assertTrue(gate.review(1))
        self.assertEqual(DamageGate(self.path).state.rounds, ())

    def test_any_positive_only_counts_for_its_group(self):
        for value in (None, 0, 26, None, 0):
            self.assertTrue(self.play(value))
        self.assertEqual(len(self.gate.state.rounds), 5)
        for i in range(5):
            self.assertEqual(self.play(0), i < 4)
        self.assertEqual(self.gate.state.rounds, (0,) * 5)

    def test_repeated_pages_lobby_and_restart_count_once(self):
        self.gate.observe(700)
        self.gate.finish()
        self.gate.begin()
        self.gate.observe(33)
        self.gate = DamageGate(self.path)
        self.gate.begin()
        self.gate.observe(33)
        self.gate.observe(None)
        self.gate.finish()
        self.gate.finish()
        self.assertEqual(self.gate.state.rounds, (33,))
        self.play(0, 25, 25)
        self.assertEqual(self.gate.state.rounds, (33, None))

    def test_total_matches_persists_across_batches_and_review(self):
        for value in (0, 0, 0, 0, 0):
            self.play(value)
        self.assertEqual(self.gate.state.total_matches, 5)
        self.assertTrue(self.gate.review(100))
        self.assertEqual(DamageGate(self.path).state.total_matches, 5)
        self.play(0)
        self.assertEqual(DamageGate(self.path).state.total_matches, 6)

    def test_corrupt_history_is_not_silently_reset(self):
        self.path.write_text('{"rounds":[true],"active":false,"readings":[]}', encoding='utf-8')
        with self.assertRaises(ValueError):
            DamageGate(self.path)

    def test_failed_write_cannot_clear_block(self):
        for _ in range(5):
            self.play(0)
        with patch('core.damage.os.replace', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.gate.review(10)
        self.assertTrue(self.gate.state.blocked)
        self.assertTrue(DamageGate(self.path).state.blocked)

    def make_bot(self):
        bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        bot.damage_gate = self.gate
        bot._tracking_damage = bot._match_requested = True
        bot.running, bot.is_paused, bot.pubg_hwnd = True, False, 123
        bot._input_lock = threading.RLock()
        bot._ground_keys = None
        bot._human_click = Mock()
        bot._human_key_hold = Mock()
        bot._human_react = Mock()
        bot._key_down = Mock(return_value=False)
        bot.toggle_desktop_icons = Mock()
        bot.bring_pubg_to_front = Mock(return_value=True)
        bot._launch_or_wait_for_pubg = Mock()
        bot.handle_password_input = Mock(return_value=False)
        bot._wait_while_running = Mock(return_value=True)
        self.frame = np.zeros((200, 400, 3), np.uint8)
        self.info = {'border': (0, 0), 'screen_pos': (0, 0), 'real_client_size': (400, 200)}
        bot.capture_game_screen = Mock(return_value=(self.frame, self.info))
        bot.find_image = Mock(side_effect=lambda im, name: (name == 'back', .99, (12, 20)))
        self.enterContext(patch('logic.bot.time.sleep'))
        self.enterContext(patch('logic.bot.win32gui.GetForegroundWindow', return_value=123))
        self.enterContext(patch('logic.bot.win32gui.IsWindow', return_value=True))
        bot.find_pubg_window = Mock(return_value=123)
        return bot

    def test_fifth_lobby_stops_before_any_match_click(self):
        for _ in range(4):
            self.play(0)
        self.gate.begin()
        bot = self.make_bot()
        bot.is_waiting_for_jump = False
        bot.find_image.side_effect = lambda im, name: (name == 'start_btn', .99, (12, 20))
        bot.capture_game_screen.side_effect = [(self.frame, self.info)]
        bot.review_damage = Mock(return_value=False)
        bot.run()
        bot.review_damage.assert_called_once_with(resume=True)
        self.assertTrue(self.gate.state.blocked)
        self.assertFalse(bot.running)
        bot._human_click.assert_not_called()
        bot.running = True
        bot._run_auto = Mock()
        bot.run()
        bot._run_auto.assert_not_called()

    def test_locked_group_without_active_round_is_not_finished_again(self):
        for _ in range(5):
            self.play(0)
        bot = self.make_bot()
        bot.request_stop = Mock()
        self.assertFalse(bot._allow_match())
        self.assertEqual(self.gate.state.rounds, (0, 0, 0, 0, 0))
        bot.request_stop.assert_not_called()

    def test_scheduled_stop_finishes_round_then_stops_before_next_match(self):
        for _ in range(4):
            self.play(2)
        self.gate.begin()
        self.gate.observe(36)
        bot = self.make_bot()
        bot.stop_after_match = True
        bot.request_stop = Mock()
        self.assertFalse(bot._allow_match())
        bot.request_stop.assert_called_once_with()
        self.assertEqual(self.gate.state.rounds, (2, 2, 2, 2, 36))
        self.assertFalse(self.gate.state.active)

    def test_bp_without_damage_survives_restart_and_counts_once(self):
        bot = self.make_bot()
        words = ([('本局获得BP：+450', 120, 100, 130, 20)], [])
        with patch('core.damage.read_words', return_value=words) as ocr:
            self.assertTrue(bot.handle_endgame(self.frame, self.info))
            self.assertEqual(ocr.call_count, 2)
        self.assertEqual(self.gate.state.total_bp, 0)
        bot.damage_gate = DamageGate(self.path)
        self.assertEqual(bot.damage_gate.state.bp_readings, (450,))
        bot._allow_match()
        bot._allow_match()
        state = DamageGate(self.path).state
        self.assertEqual((state.total_bp, state.bp_matches, state.last_bp), (450, 1, 450))
        self.assertEqual(state.rounds, (None,))

    def test_conflicting_frames_and_pages_do_not_overwrite_damage(self):
        bot = self.make_bot()
        for readings in ([(30, 8), (30, 9)], [(30, 8)] * 2 + [(30, 9)] * 2):
            with patch('logic.bot.read_settlement', side_effect=readings):
                for _ in range(len(readings) // 2):
                    bot.handle_endgame(self.frame, self.info)
            bot._allow_match()
            self.assertEqual(self.gate.state.bp_matches, 0)
            self.assertIsNone(self.gate.state.last_bp)
            self.assertEqual(self.gate.state.rounds[-1], 30)

    def test_old_history_zero_reward_and_review_preserve_bp(self):
        self.path.write_text('{"active":false,"rounds":[],"readings":[],"total_matches":7}', encoding='utf-8')
        self.gate = DamageGate(self.path)
        for bp in (120, None, 35, None, 0):
            self.gate.begin()
            self.gate.observe(None, bp=bp)
            self.gate.finish()
        self.assertTrue(self.gate.review(12))
        state = DamageGate(self.path).state
        self.assertEqual((state.total_bp, state.bp_matches, state.last_bp, state.total_matches), (155, 3, 0, 12))

    def test_two_result_frames_and_multiple_pages(self):
        bot = self.make_bot()
        with patch('logic.bot.read_settlement', side_effect=[(36, 120)] * 4):
            for _ in range(2):
                self.assertTrue(bot.handle_endgame(self.frame, self.info))
        self.assertEqual(bot._human_click.call_count, 2)
        bot._allow_match()
        self.assertEqual(self.gate.state.rounds, (36,))
        self.assertEqual(self.gate.state.total_bp, 120)

    def test_no_rating_for_training_or_generic_dialog(self):
        bot = self.make_bot()
        with patch('logic.bot.read_settlement') as ocr:
            bot._tracking_damage = False
            bot.handle_endgame(self.frame, self.info)
            bot._tracking_damage = True
            bot.find_image.side_effect = lambda im, name: (name == 'confirm', .99, (12, 20))
            bot.handle_endgame(self.frame, self.info)
            ocr.assert_not_called()
        self.assertFalse(self.gate.state.active)

    def test_manual_review_requires_stable_positive_and_never_clicks(self):
        for _ in range(5):
            self.play(None)
        bot = self.make_bot()
        zero = (0,) * 5
        positive = (0, 0, 254, 0, 68)
        bot.find_image.side_effect = AssertionError('战绩复核不检查结算按钮')
        with patch('logic.bot.read_match_history', side_effect=[positive, zero, zero, zero, positive, positive]):
            bot.review_damage()
            self.assertTrue(self.gate.state.blocked)
            bot.review_damage()
            self.assertTrue(self.gate.state.blocked)
            bot.review_damage()
        self.assertFalse(self.gate.state.blocked)
        bot._human_click.assert_not_called()
        bot.bring_pubg_to_front.assert_not_called()
        self.assertEqual(self.gate.state.bp_matches, 0)

    def test_review_focus_loss_and_wrong_page_do_not_unlock(self):
        for _ in range(5):
            self.play(0)
        bot = self.make_bot()
        with patch('logic.bot.read_match_history', side_effect=ValueError('请打开比赛记录')):
            bot.review_damage()
        with patch('logic.bot.read_match_history', return_value=(1, 0, 0, 0, 0)), \
                patch.object(bot, '_game_in_foreground', side_effect=[True, True, True, False]):
            bot.review_damage()
        self.assertTrue(self.gate.state.blocked)
        bot._human_click.assert_not_called()

    def test_auto_review_navigates_and_returns_via_top_tab_without_matching(self):
        for _ in range(4):
            self.play(None)
        self.gate.begin()
        bot = self.make_bot()
        info = ClientArea((-1450, 80), (1280, 720), False).window_info(1050)
        lobby = np.zeros((1080, 1920, 3), np.uint8)
        career = lobby.copy()
        for key, x, y in [('play', 500, 8), ('career', 710, 8), ('history', 825, 79)]:
            image = bot._load_img(key + '_tab.png')
            h, w = image.shape[:2]
            career[y:y+h, x:x+w] = image
            if key != 'history':
                lobby[y:y+h, x:x+w] = image
        # 大厅和概览每个标签都需要移动后复拍；比赛记录双读，再复核返回标签。
        frames = [lobby, lobby, career, career, career, career, career, career, lobby]
        bot.capture_game_screen.side_effect = [(frame, info) for frame in frames]
        bot._lobby_button = Mock(return_value=('start', .97, (200, 970)))
        bot.mode_vision = Mock()
        bot.mode_vision.detect.side_effect = [None, LobbyTabs('normal', {})]
        positive = (0, 0, 254, 0, 68)
        clicks = []
        bot.human_click = Mock(side_effect=lambda **kw: clicks.append(move.call_args.args[0]))
        with patch('core.history.read_words', return_value=([], [])), \
                patch('logic.bot.win32api.SetCursorPos') as move, \
                patch('logic.bot.win32gui.GetCursorPos', side_effect=lambda: move.call_args.args[0]), \
                patch('logic.bot.read_match_history', side_effect=[HistoryPageMissing(), HistoryPageMissing(),
                                                                    positive, positive]):
            self.assertIsNone(bot._allow_match(auto_review=True))
        self.assertEqual(clicks, [screen_point(info, *p) for p in [(732, 20), (861, 90), (541, 20)]])
        self.assertEqual(self.gate.state.rounds, ())
        self.assertEqual(self.gate.state.total_matches, 5)
        self.assertEqual(self.gate.state.total_bp, 0)
        bot._human_click.assert_not_called()

    def test_first_tab_missed_click_retries_without_repeating_second_tab(self):
        bot = self.make_bot()
        bot.close_activity_popup = Mock(return_value=False)
        bot._click_verified_action = Mock(return_value=True)
        career, history = ('career', (800, 24)), ('history', (850, 95))
        bot._review_tab = Mock(side_effect=[career]*4 + [history, career])
        positive = (0, 0, 254, 0, 68)
        with patch('logic.bot.read_match_history', side_effect=[HistoryPageMissing()]*6 + [positive]*2):
            self.assertEqual(bot._read_recent_matches(), positive)
        self.assertEqual([c.args[0] for c in bot._click_verified_action.call_args_list], [career, career, history])

    def test_review_scrolls_only_on_reconfirmed_list_then_samples_twice(self):
        for _ in range(5):
            self.play(0)
        bot = self.make_bot()
        scrolled = HistoryScrollRequired('未到顶部', (900, 435))
        positive = (2, 0, 0, 0, 0)
        with patch('logic.bot.win32api.SetCursorPos') as move, \
                patch('logic.bot.win32gui.GetCursorPos', side_effect=lambda: move.call_args.args[0]), \
                patch('logic.bot.win32api.mouse_event') as wheel, \
                patch('logic.bot.read_match_history', side_effect=[scrolled, scrolled, positive, positive]):
            self.assertTrue(bot.review_damage())
        wheel.assert_called_once()
        self.assertGreater(wheel.call_args.args[3], 0)
        self.assertFalse(self.gate.state.blocked)

    def test_queue_never_clicked_and_failed_lobby_return_keeps_lock(self):
        for _ in range(5):
            self.play(0)
        bot = self.make_bot()
        bot.history_vision = Mock()
        bot.history_vision.detect.return_value = {'career': (800, 12), 'play': (600, 12)}
        bot._lobby_button = Mock(return_value=('waiting', 0., None))
        bot._click_verified_action = Mock()
        with patch('logic.bot.read_match_history', side_effect=HistoryPageMissing()):
            self.assertFalse(bot.review_damage(resume=True))
        bot._click_verified_action.assert_not_called()
        bot._return_from_history = Mock(return_value=False)
        with patch('logic.bot.read_match_history', return_value=(0, 0, 254, 0, 68)):
            self.assertFalse(bot.review_damage(resume=True))
        self.assertTrue(self.gate.state.blocked)

    def test_stop_during_ocr_never_clicks_or_records(self):
        bot = self.make_bot()
        def stop(_):
            bot.request_stop()
            return 12, 50
        with patch('logic.bot.read_settlement', side_effect=stop):
            bot.handle_endgame(self.frame, self.info)
        bot._human_click.assert_not_called()
        self.assertEqual(self.gate.state.readings, ())
        self.assertEqual(self.gate.state.bp_readings, ())


class MatchHistoryTests(unittest.TestCase):
    def setUp(self):
        # 复现比赛记录的列间距和行高，不保存用户截图。
        self.frame = np.zeros((992, 1873, 3), np.uint8)
        self.frame[183:460, 1235:1243] = 72
        self.zh = [('淘汰数', 710, 150, 48, 16), ('协助次数', 832, 150, 64, 16),
                   ('伤害', 978, 150, 32, 16), ('游戏时长', 1110, 150, 64, 16),
                   ('平均伤害量', 1660, 341, 95, 19), ('55.14', 1670, 375, 84, 34)]
        self.en = []
        for i, n in enumerate(('0', '0', '254', '0', '68', '119')):
            y = 224 + 94*i
            self.frame[y:y+18, 1120:1160] = 240
            self.zh.append(('7', 730, y, 9, 18))
            self.zh.append(('4', 858, y, 9, 18))
            (self.en if i == 4 else self.zh).append((n, 993-len(n)*5, y, len(n)*10, 18))

    def read(self):
        with patch('core.damage.read_words', return_value=(self.zh, self.en)):
            return read_match_history(self.frame)

    def test_only_damage_in_first_five_rows(self):
        self.assertEqual(self.read(), (0, 0, 254, 0, 68))
        self.en.append(('264', 978, 412, 30, 18))
        self.assertEqual(self.read(), (0, 0, None, 0, 68))
        self.en.clear()
        self.assertEqual(self.read(), (0, 0, 254, 0, None))

    def test_scrolled_list_and_missing_first_row_rejected(self):
        scrolled = self.frame.copy()
        self.frame[183:460, 1235:1243] = 28
        with self.assertRaisesRegex(ValueError, '顶部'):
            self.read()
        self.frame = scrolled
        self.frame[224:242] = 0
        with self.assertRaisesRegex(ValueError, '对齐'):
            self.read()

    def test_other_page_cannot_use_average_or_single_damage_label(self):
        del self.zh[:2]
        with self.assertRaisesRegex(ValueError, '比赛记录'):
            self.read()


class DamageParserTests(unittest.TestCase):
    def test_split_characters_and_other_statistics(self):
        label = [('伤', 200, 100, 18, 19), ('害', 220, 100, 18, 19)]
        others = [('淘汰', 40, 100, 38, 20), ('7', 40, 141, 12, 17)]
        for value in ('0', '35', '999'):
            self.assertEqual(parse_damage(label + others + [(value, 200, 140, 25, 18)]), int(value))
        self.assertIsNone(parse_damage(label + others))

    def test_inline_and_above(self):
        self.assertEqual(parse_damage([('造成伤害：１２', 10, 10, 100, 20)]), 12)
        self.assertEqual(parse_damage([('伤害量', 100, 100, 60, 20), ('28', 115, 55, 25, 24)]), 28)
        self.assertEqual(parse_damage([('伤害', 100, 100, 40, 20), ('38', 164, 100, 25, 20)]), 38)

    def test_refuse_ambiguous_or_nonpersonal_damage(self):
        value = ('55', 115, 55, 25, 24)
        for name in ('受到伤害', '队伍伤害', '伤害排名', '淘汰'):
            self.assertIsNone(parse_damage([(name, 100, 100, 90, 20), value]))
        label = ('伤害', 100, 100, 40, 20)
        self.assertIsNone(parse_damage([label, value, ('2', 100, 140, 14, 20)]))
        self.assertIsNone(parse_damage([label, value, ('伤害', 320, 100, 40, 20)]))
        self.assertIsNone(parse_damage([label, ('15%', 100, 140, 32, 20)]))

    def test_english_restores_missing_number_but_not_conflicting_number(self):
        label = ('伤害', 100, 100, 40, 20)
        value = ('58', 100, 140, 24, 20)
        self.assertEqual(parse_damage([label], [value]), 58)
        self.assertIsNone(parse_damage([label, ('0', 100, 140, 12, 20)], [value]))


class BpTests(unittest.TestCase):
    def test_parse_bp_requires_explicit_label_and_nearby_value(self):
        self.assertEqual(parse_bp([('BP', 100, 100, 30, 20), ('+1,234', 140, 100, 70, 20)]), 1234)
        self.assertEqual(parse_bp([('战斗点数', 100, 100, 80, 20), ('567', 120, 130, 30, 20)]), 567)
        self.assertIsNone(parse_bp([('排名', 100, 100, 50, 20), ('1', 160, 100, 12, 20)]))
        self.assertIsNone(parse_bp([('BP', 100, 100, 30, 20), ('1', 160, 100, 12, 20),
                                   ('2', 220, 100, 12, 20)]))

    def test_ocr_variants_and_conflicts(self):
        def word(text):
            return [(text, 100, 100, 110, 20)]
        for text in ('＋１，２３４ ＢＰ', '本局BP奖励:1234', '获得BP+1234', 'bp 1234'):
            self.assertEqual(parse_bp(word(text)), 1234)
        self.assertEqual(parse_bp([], word('BP+0')), 0)
        self.assertEqual(parse_bp(word('战斗点数'), [('120', 240, 100, 40, 20)]), 120)
        self.assertIsNone(parse_bp(word('BP+123'), word('BP+125')))
        for text in ('BP加成50%', 'BP余额123', 'BP-20', 'BP12,34', 'XP+120', '获得350'):
            self.assertIsNone(parse_bp(word(text)))


if __name__ == '__main__':
    unittest.main()

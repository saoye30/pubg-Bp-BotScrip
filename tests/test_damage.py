"""挂机累计、结算识别与自动匹配入口；不调用游戏或真实键鼠。"""
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from core.bp import parse_bp
from core.damage import DamageGate, parse_damage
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

    def test_more_than_five_zero_or_missing_matches_never_stop(self):
        bot = self.make_bot()
        bot.request_stop = Mock()
        for value in [0] * 6 + [None] * 6:
            self.gate.begin()
            self.gate.observe(value, bp=10)
            self.assertTrue(bot._allow_match())
        bot.request_stop.assert_not_called()
        state = DamageGate(self.path).state
        self.assertEqual((state.total_matches, state.total_bp), (12, 120))
        self.assertEqual((state.damage_matches, state.total_damage, state.last_damage), (6, 0, None))

    def test_old_group_migrates_once_including_confirmed_zero(self):
        self.path.write_text('{"active":false,"readings":[],"rounds":[12,null,0],'
                             '"total_matches":8,"total_bp":80,"bp_matches":3}', encoding='utf-8')
        self.gate = DamageGate(self.path)
        self.play(10)
        state = DamageGate(self.path).state
        self.assertEqual((state.total_matches, state.total_bp), (9, 80))
        self.assertEqual((state.damage_matches, state.total_damage, state.last_damage), (3, 22, 10))
        self.assertNotIn('rounds', self.path.read_text(encoding='utf-8'))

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
        self.assertEqual(self.gate.state.total_damage, 33)
        self.play(0, 25, 25)
        self.assertIsNone(self.gate.state.last_damage)
        self.assertEqual((self.gate.state.damage_matches, self.gate.state.total_damage), (1, 33))

    def test_old_five_zeros_do_not_block_restart(self):
        self.path.write_text('{"active":false,"readings":[],"rounds":[0,0,0,0,0]}', encoding='utf-8')
        self.gate = DamageGate(self.path)
        bot = self.make_bot()
        bot._run_auto = Mock()
        bot.run()
        bot._run_auto.assert_called_once_with()
        self.play(14)
        self.assertEqual((self.gate.state.total_matches, self.gate.state.total_damage), (6, 14))

    def test_corrupt_history_is_not_silently_reset(self):
        self.path.write_text('{"rounds":[true],"active":false,"readings":[]}', encoding='utf-8')
        with self.assertRaises(ValueError):
            DamageGate(self.path)

    def test_failed_commit_can_be_retried_once(self):
        self.gate.begin()
        self.gate.observe(10, bp=50)
        with patch('core.damage.os.replace', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.gate.finish()
        self.assertTrue(self.gate.state.active)
        self.gate = DamageGate(self.path)
        self.gate.finish()
        self.gate.finish()
        self.assertEqual((self.gate.state.total_damage, self.gate.state.total_bp), (10, 50))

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
        self.assertEqual(self.gate.state.total_damage, 44)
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
        self.assertIsNone(state.last_damage)

    def test_conflicting_frames_and_pages_do_not_overwrite_damage(self):
        bot = self.make_bot()
        for readings in ([(30, 8), (30, 9)], [(30, 8)] * 2 + [(30, 9)] * 2):
            with patch('logic.bot.read_settlement', side_effect=readings):
                for _ in range(len(readings) // 2):
                    bot.handle_endgame(self.frame, self.info)
            bot._allow_match()
            self.assertEqual(self.gate.state.bp_matches, 0)
            self.assertIsNone(self.gate.state.last_bp)
            self.assertEqual(self.gate.state.last_damage, 30)

    def test_old_history_preserves_bp_including_zero(self):
        self.path.write_text('{"active":false,"rounds":[],"readings":[],"total_matches":7}', encoding='utf-8')
        self.gate = DamageGate(self.path)
        for bp in (120, None, 35, None, 0):
            self.gate.begin()
            self.gate.observe(None, bp=bp)
            self.gate.finish()
        state = DamageGate(self.path).state
        self.assertEqual((state.total_bp, state.bp_matches, state.last_bp, state.total_matches), (155, 3, 0, 12))

    def test_two_result_frames_and_multiple_pages(self):
        bot = self.make_bot()
        with patch('logic.bot.read_settlement', side_effect=[(36, 120)] * 4):
            for _ in range(2):
                self.assertTrue(bot.handle_endgame(self.frame, self.info))
        self.assertEqual(bot._human_click.call_count, 2)
        bot._allow_match()
        self.assertEqual(self.gate.state.total_damage, 36)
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

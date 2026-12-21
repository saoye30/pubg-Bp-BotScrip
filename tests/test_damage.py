"""对局限制、结算识别与自动匹配入口；不调用游戏或真实键鼠。"""
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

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
        self.enterContext(patch('logic.bot.win32gui.FindWindow', return_value=123))
        return bot

    def test_fifth_lobby_stops_before_any_match_click(self):
        for _ in range(4):
            self.play(0)
        self.gate.begin()
        bot = self.make_bot()
        bot.is_waiting_for_jump = False
        bot.find_image.side_effect = lambda im, name: (name == 'start_btn', .99, (12, 20))
        bot.capture_game_screen.side_effect = [(self.frame, self.info)]
        bot.run()
        self.assertTrue(self.gate.state.blocked)
        self.assertFalse(bot.running)
        bot._human_click.assert_not_called()
        bot.running = True
        bot._run_auto = Mock()
        bot.run()
        bot._run_auto.assert_not_called()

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

    def test_two_result_frames_and_multiple_pages(self):
        bot = self.make_bot()
        with patch('logic.bot.read_damage', side_effect=[36, 36, 36, 36]):
            for _ in range(2):
                self.assertTrue(bot.handle_endgame(self.frame, self.info))
        self.assertEqual(bot._human_click.call_count, 2)
        bot._allow_match()
        self.assertEqual(self.gate.state.rounds, (36,))

    def test_no_rating_for_training_or_generic_dialog(self):
        bot = self.make_bot()
        with patch('logic.bot.read_damage') as ocr:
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
        with patch('logic.bot.read_damage', side_effect=[4, 0, 0, 0, 12, 12]):
            bot.review_damage()
            self.assertTrue(self.gate.state.blocked)
            bot.review_damage()
            self.assertTrue(self.gate.state.blocked)
            bot.review_damage()
        self.assertFalse(self.gate.state.blocked)
        bot._human_click.assert_not_called()
        bot.bring_pubg_to_front.assert_not_called()

    def test_stop_during_ocr_never_clicks_or_records(self):
        bot = self.make_bot()
        def stop(_):
            bot.request_stop()
            return 12
        with patch('logic.bot.read_damage', side_effect=stop):
            bot.handle_endgame(self.frame, self.info)
        bot._human_click.assert_not_called()
        self.assertEqual(self.gate.state.readings, ())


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

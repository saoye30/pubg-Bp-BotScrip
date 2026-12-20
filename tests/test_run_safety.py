"""离线回归：不启动游戏，不切换窗口，不发送真实输入。"""
import threading
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from core import keybinds
from logic.bot import PUBGSmartMarkerV9


class RunSafetyTests(unittest.TestCase):
    def setUp(self):
        bot = self.bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        bot.running = True
        bot.is_paused = False
        bot.pubg_hwnd = 101
        bot._input_lock = threading.RLock()
        bot._ground_keys = None
        bot.keybinds = dict(keybinds.DEFAULTS)
        bot.bring_pubg_to_front = Mock(return_value=False)
        bot.capture_game_screen = Mock(return_value=(None, None))
        bot.human_key_tap = Mock()
        bot.human_key_hold = Mock()
        bot.human_click = Mock()
        bot.rotate_mouse_raw = Mock()
        bot.check_interrupt = Mock(side_effect=lambda: not bot.running)
        self.enterContext(patch('builtins.print'))
        self.sleep = self.enterContext(patch('time.sleep'))
        self.processes = self.enterContext(patch('core.mixins.psutil.process_iter', return_value=[]))
        self.kill = self.enterContext(patch('core.mixins.os.system'))
        self.launch = self.enterContext(patch('core.mixins.os.startfile'))
        self.foreground = self.enterContext(patch('logic.bot.win32gui.GetForegroundWindow', return_value=101))
        self.down = self.enterContext(patch('logic.bot.pydirectinput.keyDown', return_value=True))
        self.up = self.enterContext(patch('logic.bot.pydirectinput.keyUp', return_value=True))

    def test_stopped_before_launch_does_not_touch_game(self):
        self.bot.request_stop()
        self.assertFalse(self.bot._launch_or_wait_for_pubg())
        self.kill.assert_not_called()
        self.launch.assert_not_called()
        self.bot.bring_pubg_to_front.assert_not_called()

    def test_stop_during_launch_delay_prevents_launch(self):
        self.sleep.side_effect = lambda _: self.bot.request_stop()
        self.assertFalse(self.bot._launch_or_wait_for_pubg())
        self.sleep.assert_called_once()
        self.assertLessEqual(self.sleep.call_args.args[0], 0.1)
        self.launch.assert_not_called()
        self.bot.bring_pubg_to_front.assert_not_called()
        self.bot.human_key_tap.assert_not_called()

    def test_stop_during_window_polling_does_not_refocus(self):
        self.bot.bring_pubg_to_front.side_effect = self.bot.request_stop
        self.assertFalse(self.bot._launch_or_wait_for_pubg())
        self.launch.assert_called_once()
        self.bot.bring_pubg_to_front.assert_called_once()
        self.bot.human_key_tap.assert_not_called()

    def test_stop_during_popup_cleanup_cancels_remaining_keys(self):
        self.bot.bring_pubg_to_front.return_value = True
        self.bot.capture_game_screen.return_value = (object(), {})
        self.bot.find_image = Mock(return_value=(True, 1, (1, 2)))
        self.bot.human_key_tap.side_effect = lambda _: self.bot.request_stop()
        self.assertFalse(self.bot._launch_or_wait_for_pubg())
        self.bot.human_key_tap.assert_called_once_with('esc')

    def test_existing_process_waits_without_kill_launch_or_escape(self):
        self.processes.return_value = [Mock(info={'name': 'TslGame.exe'})]
        self.bot.bring_pubg_to_front.side_effect = [False, True]
        self.assertTrue(self.bot._launch_or_wait_for_pubg())
        self.kill.assert_not_called()
        self.launch.assert_not_called()
        self.bot.human_key_tap.assert_not_called()

    def test_unconfirmed_startup_never_sends_keys(self):
        self.bot.bring_pubg_to_front.return_value = True
        self.assertFalse(self.bot._launch_or_wait_for_pubg())
        self.launch.assert_called_once()
        self.kill.assert_not_called()
        self.bot.human_key_tap.assert_not_called()

    def run_auto_offline(self, window_valid, times):
        bot = self.bot
        bot.toggle_desktop_icons = Mock()
        bot._key_down = Mock(return_value=False)
        bot.is_waiting_for_jump = False
        bot._launch_or_wait_for_pubg = Mock()
        with patch('logic.bot.win32gui.IsWindow', return_value=window_valid), \
                patch('logic.bot.time.monotonic', side_effect=times):
            bot._run_auto()
        self.assertFalse(bot.running)
        bot._launch_or_wait_for_pubg.assert_not_called()
        self.kill.assert_not_called()
        self.launch.assert_not_called()
        bot.toggle_desktop_icons.assert_called_with(show=True)

    def test_missing_window_retries_then_stops_only_script(self):
        self.bot.bring_pubg_to_front.side_effect = [True, False, False, False]
        self.run_auto_offline(False, [0])
        self.assertEqual(self.bot.bring_pubg_to_front.call_count, 4)

    def test_watchdog_allows_two_minutes_and_stops_only_script_after_five(self):
        self.bot.bring_pubg_to_front.return_value = True
        self.run_auto_offline(True, [0, 121, 301])
        self.bot.capture_game_screen.assert_called_once()

    def test_release_failure_preserves_old_binding_for_retry(self):
        self.bot._ground_keys = {'w': True}
        self.up.side_effect = [False, True]
        with patch('core.keybinds.save') as save:
            with self.assertRaises(RuntimeError):
                self.bot.apply_keybinds(dict(keybinds.DEFAULTS, move_forward='i'), persist=True)
            save.assert_not_called()
        self.assertFalse(self.bot.running)
        self.assertEqual(self.bot.bind_key('w'), 'w')
        self.assertTrue(self.bot._ground_keys['w'])
        self.bot.request_stop()
        self.assertEqual(self.up.call_args_list, [call('w', _pause=False)] * 2)
        self.assertFalse(self.bot._ground_keys['w'])

    def test_save_failure_does_not_switch_in_memory_binding(self):
        with patch('core.keybinds.save', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.bot.apply_keybinds(dict(keybinds.DEFAULTS, move_forward='i'), persist=True)
        self.assertEqual(self.bot.bind_key('w'), 'w')

    def test_mark_requires_coordinates_and_successful_jump(self):
        self.bot.find_best_target = Mock(return_value=({'id': 1, 'name': 'test'}, (2, 3), 50))
        self.bot.convert_to_screen = Mock(return_value=(None, None))
        self.bot.wait_for_jump = Mock()
        self.assertIs(self.bot.smart_mark([], {}), False)
        self.bot.human_click.assert_not_called()
        self.bot.wait_for_jump.assert_not_called()
        self.bot.convert_to_screen.return_value = (100, 200)
        for result in (False, None, True):
            self.bot.wait_for_jump.return_value = result
            self.assertIs(self.bot.smart_mark([], {}), result is True)
            self.assertFalse(self.bot.is_waiting_for_jump)
        self.bot.wait_for_jump.side_effect = RuntimeError('capture failed')
        with self.assertRaises(RuntimeError):
            self.bot.smart_mark([], {})
        self.assertFalse(self.bot.is_waiting_for_jump)

    def prepare_flight(self):
        bot = self.bot
        bot.flying_ui_template = np.zeros((2, 2, 3), dtype=np.uint8)
        bot.find_target_on_compass = Mock(return_value=None)
        bot.get_radar_distance = Mock(return_value=10)
        bot.handle_endgame = Mock(return_value=False)
        bot.capture_game_screen.return_value = (np.zeros((8, 8, 3), dtype=np.uint8), {})
        self.window = {'game_size': (1920, 1080), 'screen_pos': (0, 0), 'border': (0, 0)}
        # 跳过开场校准，随后按可控的时钟推进平飞和俯冲。
        self.clock = self.enterContext(patch('logic.bot.time'))
        self.clock.time.side_effect = [0, 5, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        self.clock.monotonic.return_value = 1.0

    def test_flight_pause_resume_then_stop_releases_keys(self):
        self.prepare_flight()
        bot = self.bot
        bot.keybinds['move_forward'] = 'i'
        frame = bot.capture_game_screen.return_value
        def capture():
            if bot.capture_game_screen.call_count == 3:
                bot.toggle_pause()
                self.assertFalse(any(bot._ground_keys.values()))
                bot.toggle_pause()
            elif bot.capture_game_screen.call_count == 4:
                bot.request_stop()
            return frame
        bot.capture_game_screen.side_effect = capture
        self.assertFalse(bot.execute_ai_bot_behavior(self.window))
        self.assertIsNone(bot._ground_keys)
        self.assertEqual([c.args[0] for c in self.down.call_args_list].count('i'), 2)
        self.assertCountEqual([c.args[0] for c in self.up.call_args_list],
                              [c.args[0] for c in self.down.call_args_list])
        self.assertIn(call('shift', _pause=False), self.up.call_args_list)
        self.assertIn(call('d', _pause=False), self.up.call_args_list)

    def test_flight_exception_releases_held_key_and_propagates(self):
        self.prepare_flight()
        self.bot.capture_game_screen.side_effect = RuntimeError('frame lost')
        with self.assertRaisesRegex(RuntimeError, 'frame lost'):
            self.bot.execute_ai_bot_behavior(self.window)
        self.up.assert_called_once_with('w', _pause=False)
        self.assertIsNone(self.bot._ground_keys)

    def test_dive_timeout_is_not_a_confirmed_landing(self):
        self.prepare_flight()
        self.clock.time.side_effect = [0, 5, 5, 6, 7, 8, 39]
        self.assertIs(self.bot.execute_ai_bot_behavior(self.window), False)
        self.up.assert_called_once_with('w', _pause=False)
        self.assertIsNone(self.bot._ground_keys)

    def test_confirmed_landing_is_success(self):
        self.prepare_flight()
        self.clock.time.side_effect = [0, 5, 5, 6, 7, 8, 17, 17, 18, 18, 19, 19]
        with patch('logic.bot.cv2.minMaxLoc', side_effect=[(0, score, None, None) for score in (1, 0, 0)]):
            self.assertIs(self.bot.execute_ai_bot_behavior(self.window), True)
        self.assertIsNone(self.bot._ground_keys)
        self.assertCountEqual([c.args[0] for c in self.up.call_args_list], ['w', 'shift', 'd'])

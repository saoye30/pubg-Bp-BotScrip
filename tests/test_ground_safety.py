"""Offline safety checks: no real keyboard, mouse, game window or hooks."""
import threading
import unittest
from unittest.mock import patch, call

from logic.bot import PUBGSmartMarkerV9


class GroundSafetyTests(unittest.TestCase):
    def setUp(self):
        self.bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        self.bot.running = True
        self.bot.is_paused = False
        self.bot.pubg_hwnd = 101
        self.bot.image_dir = 'image'
        self.bot._input_lock = threading.RLock()
        self.bot._ground_keys = dict.fromkeys(('w', 'shift', 'd'), False)
        self.foreground = self.enterContext(patch('logic.bot.win32gui.GetForegroundWindow', return_value=101))
        self.down = self.enterContext(patch('logic.bot.pydirectinput.keyDown', return_value=True))
        self.up = self.enterContext(patch('logic.bot.pydirectinput.keyUp', return_value=True))
        self.press = self.enterContext(patch('logic.bot.pydirectinput.press'))
        self.event = self.enterContext(patch('logic.bot.win32api.keybd_event'))
        self.mouse = self.enterContext(patch('logic.bot.win32api.mouse_event'))
        self.focus = self.enterContext(patch('logic.bot.win32gui.SetForegroundWindow'))
        self.enterContext(patch('logic.bot.win32api.SetCursorPos'))
        self.enterContext(patch('builtins.print'))

    def test_pause_releases_only_held_keys(self):
        self.bot._set_ground_key('w', True)
        self.bot._set_ground_key('w', True)
        self.bot.toggle_pause()
        self.bot._set_ground_key('d', True)
        self.bot._ground_press('tab')
        self.bot.request_stop()
        self.down.assert_called_once_with('w')
        self.up.assert_called_once_with('w', _pause=False)
        self.press.assert_not_called()
        self.assertFalse(any(self.bot._ground_keys.values()))

    def test_focus_loss_cancels_interaction(self):
        self.bot._set_ground_key('shift', True)
        self.foreground.return_value = 102
        self.assertFalse(self.bot._ground_interact())
        self.bot._ground_press('space')
        self.assertFalse(self.bot.running)
        self.event.assert_not_called()
        self.press.assert_not_called()
        self.up.assert_called_once_with('shift', _pause=False)

    def test_partial_failure_does_not_skip_other_keys(self):
        self.bot._ground_keys.update(w=True, d=True)
        self.up.side_effect = [RuntimeError('mock release failure'), True, True]
        self.bot.request_stop()
        self.assertTrue(self.bot._ground_keys['w'])
        self.assertFalse(self.bot._ground_keys['d'])
        self.bot.request_stop()
        self.assertEqual(self.up.call_args_list, [call(k, _pause=False) for k in ('w', 'd', 'w')])

    def test_invalid_window_never_clicks(self):
        self.foreground.return_value = None
        self.bot.start_auto_run()
        self.mouse.assert_not_called()
        self.focus.assert_not_called()
        self.assertFalse(self.bot.running)

    def test_stop_during_capture_does_not_refocus_or_click_again(self):
        def capture():
            self.bot.request_stop()
            return None, None
        with patch.object(self.bot, 'capture_game_screen', side_effect=capture), \
                patch.object(self.bot, 'check_interrupt', return_value=False), \
                patch('logic.bot.time.time', side_effect=range(0, 5000, 60)):
            self.bot.start_auto_run()
        self.assertFalse(self.bot.running)
        self.focus.assert_not_called()
        self.assertEqual(self.mouse.call_count, 2)  # initial down/up only
        self.assertIsNone(self.bot._ground_keys)

    def test_interrupted_f_still_releases(self):
        # 按住 F 的过程中被中断，仍然必须把 F 松开（走 pydirectinput 的 SendInput 路径）
        with patch('logic.bot.time.sleep', side_effect=RuntimeError('cancel')):
            with self.assertRaises(RuntimeError):
                self.bot._ground_interact()
        self.down.assert_called_once_with('f', _pause=False)
        self.up.assert_called_once_with('f', _pause=False)

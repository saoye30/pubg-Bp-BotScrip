"""默认键输入与松键保护的离线测试，不发送真实输入。"""
import threading
import unittest
from unittest.mock import call, patch

from logic.bot import PUBGSmartMarkerV9


class DefaultKeyInputTests(unittest.TestCase):
    def setUp(self):
        bot = self.bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        bot.running = True
        bot.is_paused = False
        bot.pubg_hwnd = 101
        bot._input_lock = threading.RLock()
        bot._ground_keys = dict.fromkeys(('w', 's', 'a', 'd', 'shift', 'ctrl', 'c'), False)
        self.enterContext(patch('logic.bot.win32gui.GetForegroundWindow', return_value=101))
        self.enterContext(patch('logic.bot.win32gui.IsIconic', return_value=False))
        self.down = self.enterContext(patch('logic.bot.pydirectinput.keyDown', return_value=True))
        self.up = self.enterContext(patch('logic.bot.pydirectinput.keyUp', return_value=True))
        self.sleep = self.enterContext(patch('core.mixins.time.sleep'))

    def test_movement_releases_same_keys_without_repeating_manual_release(self):
        self.bot._set_ground_key('w', True)
        self.bot._set_ground_key('shift', True)
        self.bot._set_ground_key('shift', False)
        self.assertTrue(self.bot._ground_keys['w'])
        self.assertFalse(self.bot._ground_keys['shift'])
        self.bot.request_stop()
        self.assertEqual(self.down.call_args_list, [call('w'), call('shift')])
        self.assertEqual(self.up.call_args_list, [call('shift'), call('w', _pause=False)])
        self.assertFalse(any(self.bot._ground_keys.values()))

    def test_interact_jump_inventory_and_map_use_default_keys(self):
        self.assertTrue(self.bot._ground_interact())
        self.bot._ground_press('space')
        self.bot._ground_press('tab')
        self.assertEqual(self.bot.human_key_hold('m', duration=.15), (True, True))
        expected = [call(key, _pause=False) for key in ('f', 'space', 'tab', 'm')]
        self.assertEqual(self.down.call_args_list, expected)
        self.assertEqual(self.up.call_args_list, expected)

    def test_interrupted_hold_releases_map_key_and_propagates_error(self):
        self.sleep.side_effect = RuntimeError('cancel')
        with self.assertRaisesRegex(RuntimeError, 'cancel'):
            self.bot.human_key_hold('m', duration=.15)
        self.down.assert_called_once_with('m', _pause=False)
        self.up.assert_called_once_with('m', _pause=False)


if __name__ == '__main__':
    unittest.main()

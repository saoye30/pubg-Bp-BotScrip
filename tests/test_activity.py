"""活动中心离线回归：仅使用仓库内的图块，不依赖剪贴板和游戏窗口。"""
from threading import RLock
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from core.display import normalize_frame
from logic.bot import PUBGSmartMarkerV9


class ActivityPopupTests(unittest.TestCase):
    def setUp(self):
        bot = self.bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        bot.running, bot.is_paused, bot.pubg_hwnd = True, False, 123
        bot._input_lock, bot._ground_keys = RLock(), None
        bot.capture_game_screen = Mock()
        bot._wait_while_running = Mock(side_effect=lambda _: bot.running)
        bot.human_key_tap = Mock()
        self.enterContext(patch('builtins.print'))
        self.focus = self.enterContext(patch('logic.bot.win32gui.GetForegroundWindow', return_value=123))
        self.blank = np.zeros((1080, 1920, 3), np.uint8)
        self.popup = self.blank.copy()
        self.popup[20:75, 55:285] = bot._load_img('activity_title.png')
        self.popup[1018:1078, 55:225] = bot._load_img('activity_close.png')

    def test_requires_both_title_and_close(self):
        for half in (slice(None, 540), slice(540, None)):
            partial = self.popup.copy()
            partial[half] = 0
            self.assertFalse(self.bot.close_activity_popup(partial, {}))
        self.bot.human_key_tap.assert_not_called()
        self.bot.capture_game_screen.assert_not_called()

    def test_normalized_resolutions_preserve_detection(self):
        for size in ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)):
            with self.subTest(size=size):
                frame = normalize_frame(cv2.resize(self.popup, size))
                self.assertTrue(self.bot.activity_popup.visible(frame, {'content_size': size}))

    def test_no_key_after_manual_close_or_focus_loss(self):
        self.bot.capture_game_screen.return_value = self.blank, {}
        self.assertTrue(self.bot.close_activity_popup(self.popup, {}))
        self.bot.capture_game_screen.return_value = self.popup, {}
        self.focus.side_effect = [123, 456]
        self.assertTrue(self.bot.close_activity_popup(self.popup, {}))
        self.bot.human_key_tap.assert_not_called()
        self.assertTrue(self.bot.running)
        self.assertTrue(self.bot.is_paused)

    def test_stuck_popup_is_bounded(self):
        self.bot.capture_game_screen.return_value = self.popup, {}
        self.assertTrue(self.bot.close_activity_popup(self.popup, {}))
        self.assertEqual(self.bot.human_key_tap.call_count, 2)
        self.assertFalse(self.bot.running)

    def test_training_discards_popup_and_continues_on_fresh_frames(self):
        self.enterContext(patch('logic.bot.cursor_visible', return_value=False))
        bot = self.bot
        bot.capture_game_screen.side_effect = [(im, {}) for im in
                                               (self.popup, self.popup, self.blank, self.blank, self.blank)]
        bot.training_vision = Mock()
        bot.training_vision.lobby_action.return_value = None
        bot._wait_while_running.side_effect = [True, True, True, True, True, False]
        self.assertFalse(bot.enter_training())
        bot.human_key_tap.assert_called_once_with('esc')
        bot.training_vision.lobby_action.assert_called_once_with(self.blank, {})
        bot.training_vision.item_open.assert_not_called()

    def test_auto_handles_late_popup_before_normal_actions(self):
        bot = self.bot
        bot.bring_pubg_to_front = Mock(return_value=True)
        bot.toggle_desktop_icons = Mock()
        bot._key_down = Mock(return_value=False)
        bot.is_waiting_for_jump = False
        bot.handle_endgame = Mock(return_value=False)
        bot.handle_password_input = Mock(return_value=True)
        bot.capture_game_screen.side_effect = [(im, {}) for im in
                                               (self.blank, self.popup, self.popup, self.blank)]
        # 回放按主循环轮数结束，不依赖键盘热键。
        checks = [True] * 2 + [KeyboardInterrupt]
        with patch('logic.bot.win32gui.IsWindow', side_effect=checks):
            bot._run_auto()
        bot._key_down.assert_not_called()
        bot.human_key_tap.assert_called_once_with('esc')
        bot.handle_password_input.assert_called_once_with(self.blank, {})
        bot.handle_endgame.assert_not_called()

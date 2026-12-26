"""离线模拟社交页；只使用匿名图标和合成的队友位，不发送真实输入。"""
from threading import RLock
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from core.display import normalize_frame
from core.lobby import LobbyTabs
from logic.bot import PUBGSmartMarkerV9


class PartyTests(unittest.TestCase):
    def setUp(self):
        bot = self.bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        bot._input_lock = RLock()
        bot._ground_input_allowed = Mock(return_value=True)
        bot._wait_while_running = Mock(return_value=True)
        bot.human_key_tap = Mock()
        bot.human_click = Mock()
        bot.mode_vision = Mock()
        bot.mode_vision.detect.return_value = LobbyTabs('normal', {})
        self.vision = bot.party_vision
        self.info = {'screen_pos': (0, 0), 'border': (0, 0), 'real_client_size': (1920, 1080)}
        self.blank = np.zeros((1080, 1920, 3), np.uint8)
        self.enterContext(patch('builtins.print'))
        self.enterContext(patch('logic.bot.humanize.play_cursor_path', return_value=True))
        self.cursor = self.enterContext(patch('logic.bot.win32gui.GetCursorPos'))
        self.cursor.side_effect = [(0, 0), (1680, 1052), (1680, 1052), (390, 696)]

    @staticmethod
    def plus(frame, x, y, half):
        frame[y-half:y+half, x-1:x+1] = 145
        frame[y-1:y+1, x-half:x+half] = 145

    def lobby(self, members):
        frame = self.blank.copy()
        frame[1038:1067, 1646:1675] = self.bot._load_img('party_social.png')
        for n, x in enumerate((1513, 1557, 1601), 1):
            if n < members:
                cv2.circle(frame, (x, 1052), 12, (65, 170, 200), -1)
            else:
                self.plus(frame, x, 1052, 6)
        return frame

    def panel(self, grouped):
        frame = self.blank.copy()
        frame[1018:1078, 55:225] = self.bot._load_img('activity_close.png')
        label = self.bot._load_img('party_leave.png')
        frame[682:708, 239:326] = label if grouped else label // 3
        if not grouped:
            for y in (477, 553, 629):
                self.plus(frame, 268, y, 11)
        return frame

    def test_occupied_slots_and_empty_slots_across_sizes(self):
        for size in ((1280, 720), (1920, 1080), (2560, 1440)):
            info = {'content_size': size}
            for members in range(1, 5):
                with self.subTest(size=size, members=members):
                    frame = normalize_frame(cv2.resize(self.lobby(members), size))
                    expected = 'solo' if members == 1 else 'grouped'
                    self.assertEqual(self.vision.lobby_status(frame, info), expected)
                    self.assertIsNone(self.vision.panel_status(frame, info))
                    panel = normalize_frame(cv2.resize(self.panel(members > 1), size))
                    self.assertEqual(self.vision.panel_status(panel, info), expected)
                    self.assertIsNone(self.vision.lobby_status(panel, info))

    def test_missing_icons_and_incomplete_panel_are_unknown(self):
        for frame in (None, self.blank, self.lobby(1)):
            if frame is not None:
                frame[1040:1065, 1500:1525] = 0
            self.assertIsNone(self.vision.lobby_status(frame, self.info))
        partial = self.panel(False)
        partial[600:650, :500] = 0
        self.assertIsNone(self.vision.panel_status(partial, self.info))
        partial = self.panel(True)
        partial[1000:] = 0
        self.assertIsNone(self.vision.panel_status(partial, self.info))

    def replay(self, *frames):
        self.bot.capture_game_screen = Mock(side_effect=[(frame, self.info) for frame in frames])
        return self.bot._leave_party(self.info)

    def test_leave_once_wait_for_empty_slots_then_close(self):
        group, solo = self.panel(True), self.panel(False)
        self.assertTrue(self.replay(self.lobby(3), self.blank, group, group, group, self.blank,
                                    solo, solo, solo, self.blank, self.lobby(1)))
        self.assertEqual(self.bot.human_click.call_args_list, [call(move=False)] * 2)
        self.bot.human_key_tap.assert_called_once_with('esc')

    def test_queue_or_party_change_on_hover_cancels_open(self):
        with patch('logic.bot.ready_status', return_value=('waiting', None)):
            self.assertTrue(self.replay(self.lobby(4)))
        self.assertTrue(self.replay(self.lobby(1)))
        self.bot.human_click.assert_not_called()
        self.bot.human_key_tap.assert_not_called()

    def test_party_disappears_before_mouse_down(self):
        solo = self.panel(False)
        self.assertTrue(self.replay(self.lobby(2), self.panel(True), solo, solo, solo, self.lobby(1)))
        self.bot.human_click.assert_called_once_with(move=False)
        self.bot.human_key_tap.assert_called_once_with('esc')

    def test_no_repeated_click_or_escape_if_leave_does_not_finish(self):
        group = self.panel(True)
        self.assertFalse(self.replay(self.lobby(2), *([group] * 40)))
        self.assertEqual(self.bot.human_click.call_count, 2)
        self.bot.human_key_tap.assert_not_called()

    def test_stuck_social_page_does_not_repeat_escape(self):
        self.assertFalse(self.replay(self.lobby(4), *([self.panel(False)] * 40)))
        self.bot.human_key_tap.assert_called_once_with('esc')

    def test_focus_loss_or_pause_during_confirmation_invalidates_escape(self):
        bot = self.bot
        for reason in ('focus', 'pause'):
            with self.subTest(reason=reason):
                bot._pause_generation = 0
                bot._ground_input_allowed.return_value = True
                bot._wait_while_running.side_effect = [True, True, False]
                self.cursor.side_effect = [(0, 0), (1680, 1052)]
                solo = self.panel(False)

                def confirm():
                    yield self.lobby(2), self.info
                    yield solo, self.info
                    if reason == 'focus':
                        bot._ground_input_allowed.return_value = False
                    else:
                        bot._pause_generation += 1
                    yield solo, self.info

                bot.capture_game_screen = Mock(side_effect=confirm())
                self.assertFalse(bot._leave_party(self.info))
                bot.human_key_tap.assert_not_called()

    def test_stop_during_wait_does_not_close_a_different_page(self):
        self.bot._wait_while_running.side_effect = [True, True, False]
        self.assertFalse(self.replay(self.lobby(2), self.panel(False), self.blank))
        self.bot.human_click.assert_called_once_with(move=False)
        self.bot.human_key_tap.assert_not_called()

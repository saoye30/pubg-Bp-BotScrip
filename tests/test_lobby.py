"""F10 大厅模式离线回放，不调用真实键鼠。"""
from threading import RLock
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from core.display import ClientArea, normalize_frame
from core.strategy import StrategySettings
from logic.bot import PUBGSmartMarkerV9


class LobbyModeTests(unittest.TestCase):
    centers = {'normal': 739, 'competitive': 798, 'arcade': 874,
               'labs': 977, 'training': 1062, 'custom': 1130}

    def setUp(self):
        bot = self.bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        bot.strategy = StrategySettings()
        bot.running, bot.is_paused, bot.is_waiting_for_jump = True, False, False
        bot.pubg_hwnd, bot._input_lock = 77, RLock()
        bot._prestart_done = True
        for name in ('toggle_desktop_icons', 'request_stop', 'human_click', '_human_click',
                     '_human_key_hold', '_human_react', '_lobby_side_tasks'):
            setattr(bot, name, Mock())
        for name in ('bring_pubg_to_front', '_ground_input_allowed', '_allow_match', '_wait_while_running'):
            setattr(bot, name, Mock(return_value=True))
        for name in ('close_activity_popup', 'handle_password_input', 'handle_endgame'):
            setattr(bot, name, Mock(return_value=False))
        bot.find_image = Mock(return_value=(False, .47, None))
        self.info = ClientArea((0, 0), (1920, 1080), True).window_info(1050)
        self.enterContext(patch('builtins.print'))
        self.cursor = self.enterContext(patch('logic.bot.win32gui.GetCursorPos', return_value=(739, 105)))
        self.enterContext(patch('logic.bot.humanize.play_cursor_path', return_value=True))

    def lobby(self, selected, hover=None):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        for mode, x in self.centers.items():
            label = self.bot._load_img(mode + '_tab.png')
            if mode in (selected, hover):
                label = cv2.convertScaleAbs(label, alpha=1.55)
            if mode == selected:
                frame[125, x-16:x+16] = 115
            half = label.shape[1] // 2
            frame[93:117, x-half:x+half] = label
        return frame

    def run_frames(self, frames, iterations):
        bot = self.bot
        bot.capture_game_screen = Mock(side_effect=[(frame, self.info) for frame in frames])
        bot._key_down = Mock(return_value=False)
        # 回放按主循环轮数结束，不依赖键盘热键。
        checks = [True] * iterations + [KeyboardInterrupt]
        with patch('logic.bot.win32gui.IsWindow', side_effect=checks):
            bot._run_auto()
        bot._key_down.assert_not_called()
        bot._human_key_hold.assert_not_called()

    def test_selected_tab_not_hover_and_all_targets_across_sizes(self):
        for selected in self.centers:
            frame = self.lobby(selected, 'competitive')
            for size in ((1280, 720), (1920, 1080), (2560, 1440)):
                with self.subTest(selected=selected, size=size):
                    tabs = self.bot.mode_vision.detect(normalize_frame(cv2.resize(frame, size)), {'content_size': size})
                    self.assertEqual(tabs.selected, selected)
                    self.assertIsNone(tabs.switch_to(selected))
                    for target in ('normal', 'competitive', 'arcade'):
                        if selected != target:
                            self.assertEqual(tabs.switch_to(target), (target, (self.centers[target], 105)))

    def test_review_discards_pre_navigation_frame_before_match(self):
        bot = self.bot
        bot.find_image.return_value = True, .97, (220, 963)
        bot._allow_match.side_effect = [None, True]
        bot._lobby_side_tasks.return_value = False
        stale, fresh = self.lobby('normal'), self.lobby('normal')
        self.run_frames([stale, fresh], 2)
        bot._lobby_side_tasks.assert_called_once()
        self.assertIs(bot._lobby_side_tasks.call_args.args[0], fresh)
        self.assertEqual(bot._allow_match.call_count, 2)

    def test_start_after_standalone_review_returns_from_history(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        self.bot.history_vision = Mock()
        self.bot.history_vision.detect.return_value = {'history': (860, 92)}
        self.bot._return_from_history = Mock(return_value=True)
        self.run_frames([frame], 1)
        self.bot._return_from_history.assert_called_once_with()
        self.bot._lobby_side_tasks.assert_not_called()
        self.bot.human_click.assert_not_called()

    def test_training_to_normal_click_once_then_wait_for_start(self):
        self.run_frames([self.lobby('training'), self.lobby('training', 'normal'), self.lobby('normal')], 2)
        self.bot.human_click.assert_called_once_with(move=False)
        self.assertFalse(self.bot._prestart_done)
        self.bot._lobby_side_tasks.assert_not_called()

    def training_card(self, hover=None):
        frame = self.lobby(None, hover)
        frame[771:805, 211:253] = self.bot._load_img('training_mode.png')
        frame[946:982, 220:290] = self.bot._load_img('training_start.png')
        return frame

    def test_training_card_alone_does_not_switch_modes(self):
        self.run_frames([self.training_card(), self.training_card('normal')], 2)
        self.bot.human_click.assert_not_called()
        self.bot._human_click.assert_not_called()

    def test_training_card_opens_career_even_if_play_label_is_not_visible(self):
        frame = self.training_card()
        frame[7:31, 750:794] = self.bot._load_img('career_tab.png')
        self.bot._review_active = Mock(return_value=True)
        with patch('core.screen_ocr.read_words', return_value=([], [])), patch('core.history.read_words', return_value=([], [])):
            self.assertEqual(self.bot._review_tab(frame, self.info), ('career', (772, 19)))
            self.assertIsNone(self.bot._review_tab(frame, self.info, back=True))
            frame[946:982, 220:290] = 0
            self.assertIsNone(self.bot._review_tab(frame, self.info))

    def test_queue_on_hover_cancels_mode_change(self):
        with patch('core.screen_ocr.read_words', side_effect=[([], []), ([('取消匹配', 120, 80, 160, 25)], [])]):
            before, hover = self.lobby('competitive'), self.lobby('competitive', 'normal')
            before[950, 125] = hover[950, 125] = 255
            self.run_frames([before, hover], 1)
            self.assertEqual(self.bot.capture_game_screen.call_count, 2)
        self.bot.human_click.assert_not_called()

    def test_mode_changed_before_mouse_down_cancels_click(self):
        self.run_frames([self.lobby('training'), self.lobby('normal')], 1)
        self.bot.human_click.assert_not_called()

    def test_unchanged_page_limits_clicks_even_with_start_button(self):
        self.bot.find_image.return_value = True, .97, (232, 966)
        self.bot.strategy = StrategySettings(normal_mode=False, arcade_mode=True)
        self.cursor.return_value = (874, 105)
        self.run_frames([self.lobby('normal')] * 7, 5)
        self.assertEqual(self.bot.human_click.call_count, 3)
        self.bot._lobby_side_tasks.assert_not_called()
        self.bot._human_click.assert_not_called()

    def test_ambiguous_selection_and_transition_do_not_open_map(self):
        self.run_frames([self.lobby(None, 'normal'), np.zeros((1080, 1920, 3), np.uint8)], 2)
        self.bot.human_click.assert_not_called()

    def test_matching_button_but_wrong_mode_on_second_frame(self):
        self.bot.find_image.return_value = True, .97, (232, 966)
        self.bot.capture_game_screen = Mock(return_value=(self.lobby('competitive'), self.info))
        self.assertFalse(self.bot._confirm_match_button((232, 966)))
        self.bot._human_click.assert_not_called()

    def test_already_matching_never_clicks_cancel_or_switches_mode(self):
        frame = self.lobby('normal')
        frame[950, 125] = 255
        self.bot.find_image.return_value = True, .98, (235, 965)
        with patch('core.screen_ocr.read_words', return_value=([('取消匹配', 120, 80, 160, 25)], [])):
            self.run_frames([frame, frame], 2)
        self.bot._human_click.assert_not_called()
        self.bot._lobby_side_tasks.assert_not_called()
        self.assertTrue(self.bot._match_requested)

    def test_ready_becomes_cancel_during_second_frame(self):
        frame = self.lobby('normal')
        frame[945, 200] = 255
        self.bot.capture_game_screen = Mock(return_value=(frame, self.info))
        ready = [('准备', 160, 80, 80, 30)]
        with patch('core.screen_ocr.read_words', side_effect=[(ready, []), (ready, []),
                                                              ([('取消准备', 160, 80, 80, 30)], [])]):
            self.assertEqual(self.bot._lobby_button(frame), ('ready', 0., (200, 945)))
            self.assertTrue(self.bot._confirm_match_button((200, 945), 'ready'))
            self.assertFalse(self.bot._confirm_match_button((200, 945), 'ready'))
        self.bot._human_click.assert_called_once()

    def test_auto_waits_for_lobby_without_probing_map(self):
        self.bot.human_key_tap = Mock()
        self.bot.start_auto_run = Mock()
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[980:1015, 720:742] = self.bot._load_img('landed.png')
        self.run_frames([frame, frame], 2)
        self.bot.human_key_tap.assert_not_called()
        self.bot.start_auto_run.assert_not_called()
        self.assertNotIn('naozhong', [c.args[1] for c in self.bot.find_image.call_args_list])

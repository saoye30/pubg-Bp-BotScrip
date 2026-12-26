"""F10 大厅模式离线回放，不调用真实键鼠。"""
from threading import RLock
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from core.display import ClientArea, normalize_frame
from core.lobby import read_map_name
from core.prestart import PreStartSetup
from core.strategy import StrategySettings
from logic.bot import PUBGSmartMarkerV9


class MapNameTests(unittest.TestCase):
    def test_reads_only_title_and_joins_chinese_characters(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[720:740, 206:258] = 180
        frame[678, 230] = frame[748, 230] = frame[732, 387] = 255
        words = [('格', 348, 26, 51, 53), ('艾', 242, 26, 52, 53), ('伦', 296, 26, 50, 53)]
        with patch('core.screen_ocr.read_words', return_value=(words, [])) as ocr:
            self.assertEqual(read_map_name(frame), '艾伦格')
        title = ocr.call_args.args[0]
        self.assertGreater(title.max(), 0)
        self.assertLess(title.max(), 255)

    def test_quick_join_and_recorded_ocr_variant_are_not_target_maps(self):
        frame = np.ones((1080, 1920, 3), np.uint8)
        for label in ('快速加入', '快逸加入'):
            with self.subTest(label=label), patch('core.screen_ocr.read_words',
                    return_value=([(label, 150, 20, 180, 50)], [])):
                self.assertEqual(read_map_name(frame), '快速加入')

    def test_unreadable_title_requires_both_map_arrows(self):
        from core.lobby import map_switch_visible
        frame = np.zeros((1080, 1920, 3), np.uint8)
        for x, dx in [(380, 4), (84, -4)]:
            self.assertFalse(map_switch_visible(frame))
            points = np.array([(x-dx, 725), (x+dx, 733), (x-dx, 741)], np.int32)
            cv2.polylines(frame, [points], False, (160, 160, 160), 2)
        self.assertTrue(map_switch_visible(frame))

    def test_missing_partial_or_ambiguous_text_is_not_a_map(self):
        frame = np.ones((1080, 1920, 3), np.uint8)
        for result in (None, ([], []), ([('米拉', 260, 22, 100, 50)], []),
                       ([('荣都', 150, 22, 100, 50), ('泰戈', 350, 22, 100, 50)], [])):
            with self.subTest(result=result), patch('core.screen_ocr.read_words', return_value=result):
                self.assertIsNone(read_map_name(frame))


class LobbyModeTests(unittest.TestCase):
    centers = {'normal': 739, 'competitive': 798, 'arcade': 874,
               'labs': 977, 'training': 1062, 'custom': 1130}

    def setUp(self):
        bot = self.bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        bot.strategy = StrategySettings()
        bot.running, bot.is_paused, bot.is_waiting_for_jump = True, False, False
        bot.pubg_hwnd, bot._input_lock = 77, RLock()
        bot._prestart_done = True
        bot._leave_party = Mock(return_value=True)
        bot.party_vision = Mock()
        bot.party_vision.lobby_status.return_value = 'solo'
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
        self.bot.party_vision.lobby_status.assert_not_called()
        self.bot._leave_party.assert_not_called()

    def test_disallowed_match_skips_party_check(self):
        self.bot._allow_match.return_value = False
        self.bot.party_vision.lobby_status.return_value = 'grouped'
        self.run_frames([self.lobby('normal')], 1)
        self.bot._allow_match.assert_called_once()
        self.bot.party_vision.lobby_status.assert_not_called()
        self.bot._leave_party.assert_not_called()

    def test_grouped_leaves_before_mode_switch_even_without_start_button(self):
        self.bot.party_vision.lobby_status.return_value = 'grouped'
        self.bot._switch_lobby_mode = Mock()
        self.run_frames([self.lobby('competitive')], 1)
        self.bot._leave_party.assert_called_once()
        self.bot._switch_lobby_mode.assert_not_called()
        self.bot._lobby_side_tasks.assert_not_called()
        self.bot.human_click.assert_not_called()

    def test_grouped_ready_rechecks_fresh_solo_frame_before_side_tasks(self):
        bot = self.bot
        grouped, solo = self.lobby('normal'), self.lobby('normal')
        bot.party_vision.lobby_status.side_effect = lambda frame, info: 'grouped' if frame is grouped else 'solo'
        bot._lobby_button = Mock(return_value=('ready', 0., (200, 945)))
        bot._lobby_side_tasks.return_value = False
        self.run_frames([grouped, solo], 2)
        bot._leave_party.assert_called_once()
        self.assertFalse(bot._prestart_done)
        self.assertIs(bot.party_vision.lobby_status.call_args.args[0], solo)
        bot._lobby_side_tasks.assert_called_once()
        self.assertIs(bot._lobby_side_tasks.call_args.args[0], solo)
        bot._human_click.assert_not_called()

    def test_failed_leave_party_stops_before_next_match(self):
        bot = self.bot
        bot.party_vision.lobby_status.side_effect = ['grouped', 'solo']
        bot._leave_party.return_value = False
        bot.find_image.return_value = True, .97, (232, 966)
        bot._confirm_match_button = Mock(return_value=False)
        self.run_frames([self.lobby('normal'), self.lobby('normal')], 2)
        bot._leave_party.assert_called_once()
        bot.capture_game_screen.assert_called_once()
        bot._lobby_side_tasks.assert_not_called()
        bot._confirm_match_button.assert_not_called()
        bot._human_click.assert_not_called()

    def test_unknown_party_waits_without_switching_or_starting(self):
        bot = self.bot
        bot.party_vision.lobby_status.return_value = None
        bot.find_image.return_value = True, .97, (232, 966)
        bot._switch_lobby_mode = Mock()
        bot._confirm_match_button = Mock(return_value=False)
        self.run_frames([self.lobby('competitive'), self.lobby('normal')], 2)
        self.assertEqual(bot.party_vision.lobby_status.call_count, 2)
        self.assertEqual(bot._wait_while_running.call_count, 2)
        bot._leave_party.assert_not_called()
        bot._switch_lobby_mode.assert_not_called()
        bot._lobby_side_tasks.assert_not_called()
        bot._confirm_match_button.assert_not_called()
        bot.human_click.assert_not_called()
        bot._human_click.assert_not_called()

    def test_matching_button_but_wrong_mode_on_second_frame(self):
        self.bot.find_image.return_value = True, .97, (232, 966)
        self.bot.capture_game_screen = Mock(return_value=(self.lobby('competitive'), self.info))
        self.assertFalse(self.bot._confirm_match_button((232, 966)))
        self.bot._human_click.assert_not_called()

    def test_already_matching_never_clicks_cancel_or_switches_mode(self):
        self.bot.match_log = Mock()
        self.bot.party_vision.lobby_status.return_value = 'grouped'
        frame = self.lobby('normal')
        frame[950, 125] = 255
        self.bot.find_image.return_value = True, .98, (235, 965)
        with patch('core.screen_ocr.read_words', return_value=([('取消匹配', 120, 80, 160, 25)], [])):
            self.run_frames([frame, frame], 2)
        self.bot.party_vision.lobby_status.assert_not_called()
        self.bot._leave_party.assert_not_called()
        self.bot._human_click.assert_not_called()
        self.bot._lobby_side_tasks.assert_not_called()
        self.assertTrue(self.bot._match_requested)
        self.bot.match_log.begin.assert_called_once_with('接管匹配队列')

    def test_unknown_title_never_switches_if_target_or_missing_controls_on_hover(self):
        bot = self.bot
        bot.check_interrupt = Mock(return_value=False)
        bot.capture_game_screen = Mock(return_value=(self.lobby('normal'), self.info))
        bot._lobby_button = Mock(return_value=('start', .98, (232, 966)))
        self.cursor.return_value = (387, 732)
        for hover in ('艾伦格', None):
            with self.subTest(hover=hover), patch('core.prestart.read_map_name', side_effect=[None]*3+[hover]), \
                    patch('core.prestart.map_switch_visible', side_effect=[True]*3+[False]):
                self.assertIsNone(PreStartSetup(bot)._select_map('艾伦格'))
        bot.human_click.assert_not_called()

    def test_map_switch_ignores_stale_hover_after_pause_and_resume(self):
        bot = self.bot
        bot.check_interrupt = Mock(return_value=False)
        bot._pause_generation = 0
        bot.capture_game_screen = Mock(return_value=(self.lobby('normal'), self.info))
        bot._lobby_button = Mock(return_value=('start', .98, (232, 966)))
        self.cursor.return_value = (387, 732)
        def read(frame):
            if bot.capture_game_screen.call_count == 3:
                bot._pause_generation += 1
            return '快速加入'
        with patch('core.prestart.read_map_name', side_effect=read):
            self.assertIsNone(PreStartSetup(bot)._select_map('艾伦格'))
        bot.human_click.assert_not_called()

    def test_long_map_search_can_still_recheck_match_button(self):
        bot = self.bot
        bot._prestart_done = False
        bot._lobby_button = Mock(return_value=('start', .98, (232, 966)))
        bot._confirm_match_button = Mock(return_value=False)
        frame = self.lobby('normal')
        clock = [0.]
        def setup(*args):
            if not bot._prestart_done:
                clock[0] = 310.
                bot._prestart_done = True
                return False
            return True
        bot._lobby_side_tasks.side_effect = setup
        with patch('logic.bot.time.monotonic', side_effect=lambda: clock[0]):
            self.run_frames([frame, frame], 2)
        bot._confirm_match_button.assert_called_once_with((232, 966), 'start')

    def test_map_or_queue_changed_during_hover_cancels_switch(self):
        bot = self.bot
        frame = self.lobby('normal')
        bot.check_interrupt = Mock(return_value=False)
        bot.capture_game_screen = Mock(return_value=(frame, self.info))
        bot._lobby_button = Mock(return_value=('start', .98, (232, 966)))
        self.cursor.return_value = (387, 732)
        setup = PreStartSetup(bot)
        for name in ('艾伦格', '泰戈', None):
            with self.subTest(name=name), patch('core.prestart.read_map_name', side_effect=['米拉玛', '米拉玛', name]):
                self.assertIsNone(setup._select_map('艾伦格'))
        bot._lobby_button.side_effect = [('start', .98, (232, 966))] * 2 + [('waiting', 0., None)]
        with patch('core.prestart.read_map_name', return_value='米拉玛'):
            self.assertIsNone(setup._select_map('艾伦格'))
        bot.human_click.assert_not_called()
        bot._human_click.assert_not_called()

    def test_match_requires_target_map_on_fresh_frame(self):
        self.bot.find_image.return_value = True, .97, (232, 966)
        self.bot.capture_game_screen = Mock(return_value=(self.lobby('normal'), self.info))
        for name in (None, '米拉玛'):
            self.bot._prestart_done = True
            with self.subTest(name=name), patch('logic.bot.read_map_name', return_value=name):
                self.assertFalse(self.bot._confirm_match_button((232, 966)))
                self.assertFalse(self.bot._prestart_done)
        self.bot._human_click.assert_not_called()

    @patch('logic.bot.read_map_name', return_value='艾伦格')
    def test_match_requires_solo_on_fresh_frame(self, _map_name):
        bot = self.bot
        bot._lobby_side_tasks.return_value = True
        for state, status in (('ready', 'grouped'), ('start', None)):
            with self.subTest(state=state, status=status):
                before, fresh = self.lobby('normal'), self.lobby('normal')
                bot._lobby_button = Mock(return_value=(state, .97, (232, 966)))
                bot.match_log = Mock()
                bot._match_requested = False
                bot._human_click.reset_mock()
                bot.party_vision.lobby_status.reset_mock()
                bot.party_vision.lobby_status.side_effect = ['solo', status]
                self.run_frames([before, fresh], 1)
                bot._human_click.assert_not_called()
                bot.match_log.begin.assert_not_called()
                self.assertFalse(bot._match_requested)
                self.assertEqual(bot.party_vision.lobby_status.call_count, 2)
                self.assertIs(bot.party_vision.lobby_status.call_args.args[0], fresh)

    @patch('logic.bot.read_map_name', return_value='艾伦格')
    def test_ready_becomes_cancel_during_second_frame(self, _map_name):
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

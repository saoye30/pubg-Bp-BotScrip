"""离线验证 F8 的视觉门槛与单次点击，不切换窗口或发送键鼠。"""
from threading import RLock
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from core.display import ClientArea, normalize_frame
from core.training import TrainingVision
from logic.bot import PUBGSmartMarkerV9


class TrainingTests(unittest.TestCase):
    def setUp(self):
        bot = self.bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        bot._key_down = Mock(return_value=False)
        bot.running, bot.is_paused = True, False
        bot._input_lock = RLock()
        bot.pubg_hwnd = 77
        bot._ground_keys = None
        bot.training_vision = self.vision = TrainingVision(bot._load_img)
        bot._wait_while_running = Mock(side_effect=lambda _: bot.running)
        bot.human_click = Mock()
        bot.capture_game_screen = Mock()
        self.info = ClientArea((-2560, 0), (2560, 1440), False).window_info(1050)
        self.enterContext(patch('builtins.print'))
        self.foreground = self.enterContext(patch('logic.bot.win32gui.GetForegroundWindow', return_value=77))
        self.cursor = self.enterContext(patch('logic.bot.win32gui.GetCursorPos', return_value=(0, 0)))
        self.move = self.enterContext(patch('logic.bot.humanize.play_cursor_path', return_value=True))
        self.enterContext(patch('logic.bot.cursor_visible', return_value=False))
        self.blank = np.zeros((1080, 1920, 3), np.uint8)

    def lobby(self, selected=True):
        frame = self.blank.copy()
        label = self.bot._load_img('training_tab.png')
        if selected:
            label = cv2.convertScaleAbs(label, alpha=1.5)
            frame[125, 1047:1078] = 115
        frame[93:117, 1042:1082] = label
        frame[771:805, 211:253] = self.bot._load_img('training_mode.png')
        frame[946:982, 220:290] = self.bot._load_img('training_start.png')
        return frame

    def test_select_tab_then_start_at_multiple_sizes(self):
        for size in ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)):
            for selected in (False, True):
                with self.subTest(size=size, selected=selected):
                    frame = normalize_frame(cv2.resize(self.lobby(selected), size))
                    action = self.vision.lobby_action(frame, {'content_size': size})
                    self.assertEqual(action[0], 'start' if selected else 'tab')
                    self.assertFalse(self.vision.standing(frame, self.info))

    def test_item_refresh_sequence_prefers_rifles_then_m416(self):
        frame = self.blank.copy()
        title = self.bot._load_img('training_spawner.png')
        rifles = self.bot._load_img('training_rifles.png')
        m416 = self.bot._load_img('training_m416.png')
        frame[80:80 + title.shape[0], 60:60 + title.shape[1]] = title
        frame[217:217 + rifles.shape[0], 100:100 + rifles.shape[1]] = rifles
        self.assertEqual(self.vision.item_action(frame, self.info)[0], 'rifles')
        frame[217:217 + rifles.shape[0], 100:100 + rifles.shape[1]] = 0
        frame[337:337 + m416.shape[0], 225:225 + m416.shape[1]] = m416
        self.assertEqual(self.vision.item_action(frame, self.info)[0], 'm416')

    def test_no_start_on_generic_button_missing_card_or_hover(self):
        frame = self.lobby()
        frame[946:982, 220:290] = frame[946:982, 220:290, ::-1]
        self.assertIsNone(self.vision.lobby_action(frame, self.info))
        frame = self.lobby()
        frame[770:810] = 0
        self.assertIsNone(self.vision.lobby_action(frame, self.info))
        frame = self.lobby()
        frame[125] = 0
        self.assertEqual(self.vision.lobby_action(frame, self.info)[0], 'tab')
        self.assertIsNone(self.vision.lobby_action(self.blank, self.info))

    def test_switch_and_start_once_then_require_two_consecutive_hud_frames(self):
        ground = self.blank.copy()
        ground[980:1015, 720:742] = self.bot._load_img('landed.png')
        tab, start = self.lobby(False), self.lobby()
        self.bot.human_key_tap = Mock()
        self.bot._click_training_item = Mock(return_value=True)
        opened = self.spawner(True)
        frames = [tab, tab, start, start, start, tab, self.blank, ground, self.blank, ground, ground,
                  opened, self.spawner(True, count=1), ground, ground]
        self.bot.capture_game_screen.side_effect = [(frame, self.info) for frame in frames]
        self.cursor.side_effect = [(0, 0), (-1144, 140), (0, 0), (-2220, 1285)]
        self.assertTrue(self.bot.enter_training())
        self.assertEqual(self.bot.capture_game_screen.call_count, len(frames))
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call(','), call('esc')])
        self.assertEqual(self.bot.human_click.call_args_list, [call(move=False)] * 2)

    def test_no_click_when_mode_changes_or_focus_lost_during_move(self):
        self.cursor.return_value = (-2220, 1285)
        action = self.vision.lobby_action(self.lobby(), self.info)
        self.bot.capture_game_screen.return_value = self.lobby(False), self.info
        self.assertFalse(self.bot._click_training(action, self.info))
        self.bot.capture_game_screen.return_value = self.lobby(), self.info
        self.foreground.side_effect = [77, 99]
        self.assertFalse(self.bot._click_training(action, self.info))
        self.bot.human_click.assert_not_called()
        self.assertTrue(self.bot.running)
        self.assertTrue(self.bot.is_paused)

    def test_loading_timeout_does_not_repeat_start(self):
        self.bot.capture_game_screen.return_value = self.lobby(), self.info
        self.bot._click_training = Mock(return_value=True)
        self.bot.training_ready = Mock(return_value=False)
        self.assertFalse(self.bot.enter_training())
        self.assertEqual(self.bot._click_training.call_count, 4)

    def test_stopped_during_wait_does_not_click(self):
        self.bot.capture_game_screen.return_value = self.blank, self.info
        self.bot._wait_while_running.side_effect = [True, False]
        self.assertFalse(self.bot.enter_training())
        self.move.assert_not_called()
        self.bot.human_click.assert_not_called()

    def spawner(self, opened=False, hover=False, count=0):
        frame = self.blank.copy()
        if count is not None:
            name = 'training_count_one.png' if count else 'training_count_zero.png'
            frame[684:705, 1798:1827] = self.bot._load_img(name)
        for name, x, y in [('training_spawner', 60, 90), ('training_rifles', 100, 217),
                           ('training_m416', 225, 366)]:
            if name == 'training_m416' and not opened:
                continue
            im = self.bot._load_img(name + '.png')
            h, w = im.shape[:2]
            frame[y:y+h, x:x+w] = 255 - im if hover and name == 'training_m416' else im
        return frame

    def test_post_match_clicks_dark_then_hovered_m416_once(self):
        bot = self.bot
        bot.human_key_tap = Mock()
        closed, opened, hover = self.spawner(), self.spawner(True), self.spawner(True, True)
        ground = self.blank.copy()
        ground[980:1015, 720:742] = bot._load_img('landed.png')
        bot.capture_game_screen.side_effect = [(f, self.info) for f in
                                               (closed, opened, hover, self.spawner(True, True, 1), ground, ground)]
        def position(point):
            self.cursor.return_value = point
        with patch('logic.bot.win32api.SetCursorPos', side_effect=position) as move:
            self.assertTrue(bot._equip_training(closed, self.info))
        self.move.assert_not_called()
        self.assertEqual(move.call_count, 2)
        self.assertEqual(bot.human_click.call_args_list, [call(move=False)] * 2)
        bot.human_key_tap.assert_called_once_with('esc')

    def test_lost_hover_does_not_click_category_again(self):
        bot = self.bot
        bot._click_training_item = Mock(side_effect=[False, True])
        bot.human_key_tap = Mock()
        ground = self.blank.copy()
        ground[980:1015, 720:742] = bot._load_img('landed.png')
        ground[1000:1051, 1718:1868] = bot._load_img('training_m416_icon.png')
        bot.capture_game_screen.side_effect = [(f, self.info) for f in
            (self.spawner(), self.spawner(True, True), ground, ground)]
        self.assertTrue(bot._equip_training(self.spawner(True), self.info))
        self.assertEqual([c.args[0][0] for c in bot._click_training_item.call_args_list], ['m416', 'm416'])
        bot.human_key_tap.assert_not_called()

    def test_resume_only_with_two_island_frames(self):
        island = self.blank.copy()
        island[30:987, 430:1491] = self.bot._load_img('training_map_reference.png')
        stance = self.blank.copy()
        stance[980:1015, 720:742] = self.bot._load_img('landed.png')
        self.bot.human_key_tap = Mock()
        for frame in (island, self.training_hud()):
            frames = [stance, stance, frame, self.blank, frame, frame]
            self.bot.capture_game_screen.side_effect = [(f, self.info) for f in frames]
            self.assertTrue(self.bot.enter_training())
            self.assertEqual(self.bot.capture_game_screen.call_count, len(frames))
            self.bot.capture_game_screen.reset_mock()
        self.bot.human_key_tap.assert_not_called()
        self.bot.human_click.assert_not_called()

    def test_no_training_takeover_before_lobby(self):
        bot = self.bot
        bot.human_key_tap = Mock()
        bot._wait_while_running.side_effect = [True, True, True, False]
        bot.capture_game_screen.side_effect = [(self.spawner(True), self.info), (self.blank, self.info)]
        with patch.object(self.vision, 'item_open') as spawner, patch.object(bot, 'training_ready') as ground:
            self.assertFalse(bot.enter_training())
        spawner.assert_not_called()
        ground.assert_not_called()
        bot.human_key_tap.assert_not_called()
        bot.human_click.assert_not_called()

    def test_comma_retries_bounded(self):
        bot = self.bot
        bot.human_key_tap = Mock()
        bot.training_ready = Mock(return_value=True)
        bot.capture_game_screen.return_value = self.blank, self.info
        self.assertFalse(bot._equip_training(self.blank, self.info))
        self.assertEqual(bot.human_key_tap.call_args_list, [call(','), call(',')])

    def test_resume_only_switches_after_two_visible_self_frames(self):
        from core.damage_mode import CLASS_BODY, Detection
        bot = self.bot
        bot.human_key_tap = Mock(return_value=(True, True))
        bot.check_interrupt = Mock(return_value=False)
        bot.capture_game_screen.return_value = self.training_hud(), self.info
        bot.training_detector = Mock()
        body = Detection(550, 435, 910, 1077, .91, CLASS_BODY)
        for frames in (([], []), ([body], [])):
            bot.training_detector.detect.side_effect = frames
            self.assertTrue(bot.prepare_training_view())
            bot.human_key_tap.assert_not_called()
        bot.training_detector.detect.side_effect = [[body], [body]]
        self.assertTrue(bot.prepare_training_view())
        bot.human_key_tap.assert_called_once_with('v')

    def test_training_view_never_toggles_in_menu_or_after_stop(self):
        bot = self.bot
        bot._training_new_match = True
        bot.human_key_tap = Mock()
        bot.check_interrupt = Mock(return_value=False)
        bot.capture_game_screen.return_value = self.training_hud(), self.info
        with patch('logic.bot.cursor_visible', return_value=True):
            self.assertFalse(bot.prepare_training_view())
        bot.request_stop()
        self.assertFalse(bot.prepare_training_view())
        bot.human_key_tap.assert_not_called()

    def test_training_worker_from_m416_through_real_island_mark_to_ground(self):
        from main import DashboardApp
        from core.strategy import StrategySettings
        app = DashboardApp.__new__(DashboardApp)
        app.controller = bot = self.bot
        app._launch_worker = lambda title, target: target()
        bot.strategy = StrategySettings(training_area='城镇房区')
        bot.bring_pubg_to_front = Mock(return_value=True)
        bot.check_interrupt = Mock(return_value=False)
        bot.human_key_tap = Mock(return_value=(True, True))
        bot.start_auto_run = Mock()
        bot._click_training = Mock(return_value=True)
        bot._click_training_item = Mock(return_value=True)
        info = ClientArea((0, 0), (1920, 1080), True).window_info(1050)
        ground = self.training_hud()
        island = self.blank.copy()
        island[30:987, 430:1491] = bot._load_img('training_map_reference.png')
        self.cursor.return_value = (1096, 681)
        self.enterContext(patch('logic.bot.win32api.SetCursorPos'))
        self.enterContext(patch('core.training_map.TrainingMap._wheel', return_value=True))
        marked = island.copy()
        marked[670:677, 1093:1100] = (0, 240, 255)
        frames = (self.lobby(), self.spawner(True), self.spawner(True, True, 1), ground, ground,
                  self.blank, ground, island, island, island, marked, marked, ground, ground)
        bot.capture_game_screen.side_effect = [(f, info) for f in frames]
        with patch('main.AutoGameSession') as factory:
            app.start_test()
            factory.return_value.begin.assert_called_once_with()
            factory.return_value.finish.assert_called_once_with()
        self.assertEqual(bot._click_training_item.call_args.args[0][0], 'm416')
        self.assertEqual(bot.human_key_tap.call_args_list, [call('esc'), call('m'), call('delete'), call('m'), call('v')])
        bot.human_click.assert_called_once_with(move=False, button='right')
        bot.start_auto_run.assert_called_once_with(training=True)

    def training_hud(self):
        frame = self.blank.copy()
        frame[26:55, 1806:1884] = self.bot._load_img('training_joined.png')
        frame[758:779, 1767:1848] = self.bot._load_img('training_hint.png')
        return frame

    def test_training_hud_without_stance_requires_two_cues(self):
        ground = self.training_hud()
        for size in ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)):
            with self.subTest(size=size):
                img = normalize_frame(cv2.resize(ground, size))
                self.assertTrue(self.bot.training_ready(img, {'content_size': size}))
        ground[758:779, 1767:1848] = 0
        self.assertFalse(self.bot.training_ready(ground, self.info))
        ground[25:55, 1683:1736] = self.bot._load_img('training_time.png')
        self.assertTrue(self.bot.training_ready(ground, self.info))
        ground[90:131, 60:250] = self.bot._load_img('training_spawner.png')
        self.assertFalse(self.bot.training_ready(ground, self.info))

    def test_dark_row_does_not_confirm_hover(self):
        frame = self.spawner(True)
        action = self.vision.item_action(frame, self.info)
        self.bot.capture_game_screen.return_value = frame, self.info
        def move(point):
            self.cursor.return_value = point
        with patch('logic.bot.win32api.SetCursorPos', side_effect=move):
            self.assertFalse(self.bot._click_training_item(action, self.info))
        self.bot.human_click.assert_not_called()

    def test_click_missed_retry_then_wait_for_item_before_escape(self):
        bot = self.bot
        bot._click_training_item = Mock(return_value=True)
        bot.human_key_tap = Mock()
        empty, received = self.spawner(True, True), self.spawner(True, True, 1)
        ground = self.training_hud()
        frames = [empty] * 4 + [empty, received, ground, ground]
        bot.capture_game_screen.side_effect = [(f, self.info) for f in frames]
        self.assertTrue(bot._equip_training(self.spawner(True), self.info))
        self.assertEqual(bot._click_training_item.call_count, 2)
        bot.human_key_tap.assert_called_once_with('esc')

    def test_unconfirmed_click_never_escapes_or_enters_map(self):
        bot = self.bot
        bot.human_key_tap = Mock()
        for count in (0, None, 1):
            with self.subTest(count=count):
                bot._click_training_item = Mock(return_value=True)
                frame = self.spawner(True, True, count)
                bot.capture_game_screen.return_value = frame, self.info
                self.assertFalse(bot._equip_training(frame, self.info))
                self.assertEqual(bot._click_training_item.call_count, 3)
                bot.human_key_tap.assert_not_called()

    def test_menu_closed_empty_handed_reopens_before_moving_on(self):
        bot = self.bot
        bot._click_training_item = Mock(return_value=True)
        bot.human_key_tap = Mock()
        ground = self.training_hud()
        frames = [ground, ground, self.spawner(True), self.spawner(True, True, 1), ground, ground]
        bot.capture_game_screen.side_effect = [(f, self.info) for f in frames]
        self.assertTrue(bot._equip_training(self.spawner(True), self.info))
        self.assertEqual(bot.human_key_tap.call_args_list, [call(','), call('esc')])
        self.assertEqual(bot._click_training_item.call_count, 2)

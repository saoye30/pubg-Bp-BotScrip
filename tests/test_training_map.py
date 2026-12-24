import unittest

import cv2
import numpy as np

from core.display import ClientArea, normalize_frame
from core.training_map import TrainingMapVision


class TrainingMapVisionTests(unittest.TestCase):
    def setUp(self):
        self.vision = TrainingMapVision(lambda name: cv2.imread('image/' + name))
        self.reference = cv2.imread('image/training_map_reference.png')

    def frame(self, size):
        w, h = size
        canvas = np.zeros((h, w, 3), np.uint8)
        # 额外模拟裁剪图非等比缩放至正方形的情形。
        side = min(w, h)
        view = cv2.resize(self.reference, (side, side))
        x = (w - side) // 2
        canvas[:, x:x + side] = view
        return normalize_frame(canvas), ClientArea((0, 0), size, True).window_info(1050)

    def test_identifies_training_map_and_nearest_house_at_multiple_sizes(self):
        for size in ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)):
            with self.subTest(size=size):
                frame, info = self.frame(size)
                view = self.vision.locate(frame, info)
                self.assertIsNotNone(view)
                self.assertIsNotNone(view.player)
                name, point = view.action(info, '就近房屋')
                self.assertEqual(name, '训练仓库 (685, 708)')
                self.assertGreater(point[0], 0)
                self.assertGreater(point[1], 0)

    def test_zoom_reprojects_same_building_and_reselection_skips_it(self):
        frame, info = self.frame((1920, 1080))
        base = self.vision.locate(frame, info)
        area, world = base.select('城镇房区')
        self.assertNotEqual(world, base.select(area, [world])[1])
        x, y = base.project(world)
        matrix = cv2.getRotationMatrix2D((420+x, y), 0, 2.)
        matrix[:, 2] += (42, -55)
        detail = self.vision.locate(cv2.warpAffine(frame, matrix, (1920, 1080)), info)
        self.assertIsNotNone(detail)
        np.testing.assert_allclose(detail.project(world), (x+42, y-55), atol=2)

    def test_target_area_can_be_selected_without_formal_map_assets(self):
        frame, info = self.frame((1920, 1080))
        view = self.vision.locate(frame, info)
        for area in ('城镇房区', '训练仓库', '码头', '加油站', '赛车场'):
            with self.subTest(area=area):
                self.assertIsNotNone(view.action(info, area))
        self.assertIsNone(view.action(info, '不自动标点'))


class TrainingMapFlowTests(unittest.TestCase):
    def setUp(self):
        from threading import RLock
        from unittest.mock import Mock, patch
        from core.strategy import StrategySettings
        from logic.bot import PUBGSmartMarkerV9
        bot = self.bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        bot.strategy = StrategySettings(training_area='城镇房区')
        bot._input_lock = RLock()
        bot._ground_input_allowed = Mock(return_value=True)
        bot._wait_while_running = Mock(return_value=True)
        bot.check_interrupt = Mock(return_value=False)
        bot.training_ready = Mock(return_value=True)
        bot.human_key_tap, bot.human_click = Mock(), Mock()
        bot.capture_game_screen = Mock()
        self.visible = self.enterContext(patch('logic.solo.cursor_visible', return_value=True))
        self.move = self.enterContext(patch('logic.bot.win32api.SetCursorPos'))
        self.enterContext(patch('logic.bot.win32gui.GetCursorPos', side_effect=lambda: self.move.call_args.args[0]))
        self.enterContext(patch('logic.bot.humanize.play_cursor_path', return_value=True))
        self.wheel = self.enterContext(patch('core.training_map.TrainingMap._wheel', return_value=True))
        self.info = ClientArea((0, 0), (1920, 1080), True).window_info(1050)
        self.blank = np.zeros((1080, 1920, 3), np.uint8)
        self.island = self.blank.copy()
        self.island[30:987, 430:1491] = bot._load_img('training_map_reference.png')

        self.marked = self.island.copy()
        cv2.circle(self.marked, (1105, 664), 6, (0, 230, 255), 3)

    def success(self):
        return (self.island, self.island, self.island, self.marked, self.marked)

    def replay(self, *frames):
        self.bot.capture_game_screen.side_effect = [(frame, self.info) for frame in frames]
        return self.bot.prepare_training_map()

    def test_ground_opens_marks_and_closes_once(self):
        from unittest.mock import call
        self.assertTrue(self.replay(self.blank, *self.success()))
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call('m'), call('delete'), call('m')])
        self.bot.human_click.assert_called_once_with(move=False, button='right')

        self.assertTrue(self.bot._training_route.active)
        self.move.assert_called_once_with((1105, 671))
        self.assertTrue(self.bot._training_route.coarse)
        self.assertEqual(self.bot._training_route.area, '城镇房区')
        self.assertEqual(self.bot._training_route.excluded, [])
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12])

    def test_unrecognized_zoom_rechecks_same_building_on_overview(self):
        from core.landing_map import HouseRoute
        route = self.bot._training_route = HouseRoute()
        detail_pin = self.island.copy()
        cv2.circle(detail_pin, (1094, 677), 6, (0, 230, 255), 3)
        self.bot.capture_game_screen.side_effect = [(frame, self.info) for frame in
            (self.island, self.island, self.blank, self.blank, self.island, self.island, detail_pin, detail_pin)]
        self.assertTrue(self.bot.prepare_training_map(route))
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12, 3, -3])
        self.bot.human_click.assert_called_once_with(move=False, button='right')
        self.assertTrue(self.bot._training_route.active)
        self.assertEqual(self.bot._training_route.excluded, [(665, 654)])

    def test_training_route_does_not_reopen_map_after_reaching_area(self):
        self.assertTrue(self.replay(*self.success()))
        route = self.bot._training_route
        now = route.started
        self.assertTrue(route.follow(now + 1, 115, True))
        self.assertTrue(route.follow(now + 3, 55, True))
        self.assertFalse(route.follow(now + 4, 51, True))
        self.assertFalse(route.due(now + 4))
        self.assertTrue(route.coarse)
        self.assertEqual(route.remaining, 0)
        # 地面阶段不再缩放或重新标记地图。
        base = self.island.copy()
        base[730:755, 1141:1168] = 45
        cv2.circle(base, (1117, 701), 9, (0, 230, 255), -1)
        zoom = cv2.getRotationMatrix2D((1095, 684), 0, 2.)
        detail = cv2.warpAffine(base, zoom, (1920, 1080))
        cv2.rectangle(detail, (1119, 698), (1159, 738), (45, 45, 45), -1)
        cv2.circle(detail, (1139, 718), 9, (0, 230, 255), -1)
        marked = detail.copy()
        def click(*args, **kwargs):
            cv2.circle(marked, self.move.call_args.args[0], 7, (0, 230, 255), 3)
        self.bot.human_click.side_effect = click

    def test_crosshair_overlay_does_not_block_right_click(self):
        hover = self.island.copy()
        cv2.drawMarker(hover, (1105, 671), (255, 255, 255), cv2.MARKER_CROSS, 86, 3)
        self.assertTrue(self.replay(self.island, self.island, hover, self.marked, self.marked))
        self.bot.human_click.assert_called_once_with(move=False, button='right')
        self.assertTrue(self.bot._training_route.active)

    def test_no_new_yellow_pin_disables_old_compass(self):
        self.assertTrue(self.replay(*([self.island] * 9)))
        self.assertFalse(self.bot._training_route.active)
        self.assertEqual(self.bot._training_route.remaining, 0)

    def test_opt_out_does_not_touch_map(self):
        from dataclasses import replace
        self.bot.strategy = replace(self.bot.strategy, training_area='不自动标点')
        self.assertTrue(self.replay())
        self.assertIsNone(self.bot._training_route)
        self.wheel.assert_not_called()
        self.bot.human_key_tap.assert_not_called()

    def test_open_map_dragged_before_click_only_closes(self):
        moved = np.roll(self.island, 40, axis=1)
        self.assertTrue(self.replay(self.island, self.island, moved, moved))
        self.assertEqual([c.args[0] for c in self.bot.human_key_tap.call_args_list], ['delete', 'm'])
        self.bot.human_click.assert_not_called()

    def test_fixed_area_can_mark_registered_entrance_without_player(self):
        island = self.island.copy()
        island[730:755, 1141:1168] = 45
        self.assertIsNone(self.bot.training_map_vision.locate(island, self.info).player)
        marked = island.copy()
        cv2.circle(marked, (1105, 664), 6, (0, 230, 255), 3)
        self.assertTrue(self.replay(island, island, island, marked, marked))
        self.bot.human_click.assert_called_once_with(move=False, button='right')
        self.assertTrue(self.bot._training_route.active)
        self.assertEqual(self.bot._training_route.waypoint, (675, 641))

    def test_nearest_area_still_requires_player(self):
        from dataclasses import replace
        self.bot.strategy = replace(self.bot.strategy, training_area='就近房屋')
        island = self.island.copy()
        island[730:755, 1141:1168] = 45
        self.assertTrue(self.replay(island, island, island))
        self.bot.human_click.assert_not_called()
        self.assertFalse(self.bot._training_route.active)

    def test_two_player_candidates_prevent_click(self):
        cv2.circle(self.island, (900, 420), 9, (0, 225, 225), -1)
        self.assertTrue(self.replay(self.island, self.island, self.island))
        self.bot.human_click.assert_not_called()
        self.assertEqual([c.args[0] for c in self.bot.human_key_tap.call_args_list], ['delete', 'm'])

    def test_formal_map_does_not_trigger_mark_or_toggle_again(self):
        other = self.blank.copy()
        other[:, 420:1500] = cv2.resize(self.bot._load_img('map.png'), (1080, 1080))
        self.bot.training_ready.side_effect = lambda frame, info: frame is self.blank
        self.assertFalse(self.replay(self.blank, *([other] * 12)))
        self.bot.human_key_tap.assert_called_once_with('m')
        self.bot.human_click.assert_not_called()

    def test_transient_frame_after_esc_does_not_abort(self):
        from unittest.mock import call
        self.bot.training_ready.side_effect = [False, True, True]
        self.assertTrue(self.replay(None, self.blank, self.blank, *self.success()))
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call('m'), call('delete'), call('m')])
        self.bot.human_click.assert_called_once_with(move=False, button='right')

    def test_missed_map_key_retries_once_on_confirmed_ground(self):
        from unittest.mock import call
        self.assertTrue(self.replay(*([self.blank] * 13), *self.success()))
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call('m'), call('m'), call('delete'), call('m')])
        self.bot.human_click.assert_called_once_with(move=False, button='right')

    def test_no_repeated_toggle_on_unknown_screen(self):
        self.bot.training_ready.side_effect = [True, True, False]
        self.assertFalse(self.replay(*([self.blank] * 13)))
        self.bot.human_key_tap.assert_called_once_with('m')
        self.bot.human_click.assert_not_called()

    def test_repeated_failure_stops_after_two_presses(self):
        self.assertFalse(self.replay(*([self.blank] * 25)))
        self.assertEqual(self.bot.human_key_tap.call_count, 2)
        self.bot.human_click.assert_not_called()

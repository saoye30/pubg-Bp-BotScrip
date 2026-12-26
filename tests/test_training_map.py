import unittest

import cv2
import numpy as np

from core.display import ClientArea, map_view, normalize_frame
from core.landing_map import HouseRoute, LandingMap
from core.training_map import BUILDINGS, TrainingMap, TrainingMapVision, _on_roof


class TrainingPinTests(unittest.TestCase):
    def test_scene_pin_ignores_crosshair_hud_solid_patches_and_ambiguous_pins(self):
        from core.training_map import scene_pin_x
        frame = np.zeros((1080, 1920, 3), np.uint8)
        yellow = (0, 240, 240)
        def pin(x, y):
            cv2.circle(frame, (x, y), 4, yellow, 1)
            cv2.polylines(frame, [np.array([(x-3, y+3), (x, y+7), (x+3, y+3)])], False, yellow, 1)
        cv2.drawMarker(frame, (960, 540), yellow, cv2.MARKER_CROSS, 48, 2)
        cv2.rectangle(frame, (830, 440), (839, 453), yellow, -1)
        pin(1750, 910)
        self.assertIsNone(scene_pin_x(frame))
        pin(700, 498)
        self.assertAlmostEqual(scene_pin_x(frame), 700, delta=1)
        pin(1200, 460)
        self.assertIsNone(scene_pin_x(frame))


class TrainingMapVisionTests(unittest.TestCase):
    def setUp(self):
        self.vision = TrainingMapVision(lambda name: cv2.imread('image/' + name))
        self.reference = cv2.imread('image/training_map_reference.png')

    def test_all_registered_points_are_inside_solid_roof_pixels(self):
        hsv = cv2.cvtColor(self.reference, cv2.COLOR_BGR2HSV)
        for area, roofs in BUILDINGS.items():
            for x, y in roofs:
                with self.subTest(area=area, roof=(x, y)):
                    patch = hsv[y-1:y+2, x-1:x+2]
                    self.assertEqual(cv2.countNonZero(cv2.inRange(patch, (18, 32, 170), (35, 112, 235))), 9)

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
        for size in ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160), (2560, 1080), (1280, 1024)):
            with self.subTest(size=size):
                frame, info = self.frame(size)
                view = self.vision.locate(frame, info)
                self.assertIsNotNone(view)
                self.assertIsNotNone(view.player)
                name, point = view.action(info, '就近房屋')
                self.assertEqual(name, '训练仓库 (685, 706)')
                self.assertGreater(point[0], 0)
                self.assertGreater(point[1], 0)
                island = map_view(frame, info)[:, 420:1500]
                for roofs in BUILDINGS.values():
                    for world in roofs:
                        pixel = tuple(map(round, view.project(world)))
                        self.assertTrue(_on_roof(island, pixel, view.transform.diagonal()), world)

    def test_high_zoom_registers_original_warehouse_instead_of_yard(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[30:987, 430:1491] = self.reference
        info = ClientArea((0, 0), (1920, 1080), True).window_info(1050)
        zoom = cv2.getRotationMatrix2D((1115, 736), 0, 8.)
        zoom[:, 2] += (72, 83)
        detail = cv2.warpAffine(frame, zoom, (1920, 1080))
        view = self.vision.locate(detail, info)
        self.assertIsNotNone(view)
        roof = view.project(BUILDINGS['训练仓库'][0])
        np.testing.assert_allclose(roof, (767, 819), atol=3)
        self.assertTrue(_on_roof(detail[:, 420:1500], tuple(map(round, roof)), view.transform.diagonal()))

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
        bot._key_down = Mock(return_value=False)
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
        cv2.circle(self.marked, (1096, 674), 6, (0, 230, 255), 3)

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
        self.move.assert_called_once_with((1096, 681))
        self.assertEqual(self.bot._training_route.waypoint, (666, 651))
        self.assertTrue(self.bot._training_route.coarse)
        self.assertEqual(self.bot._training_route.area, '城镇房区')
        self.assertEqual(self.bot._training_route.excluded, [])
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12])

    def test_training_wheel_uses_same_roof_screen_point_on_offset_ultrawide(self):
        from unittest.mock import patch
        info = ClientArea((-2560, 45), (2600, 1140), False).window_info(1050, (20, 30, 2560, 1080))
        # 训练岛 1080 方图的 (676, 681) 相对中心为 (+136, +141)，不可加正式图偏移。
        with patch('core.landing_map.win32api.mouse_event') as scroll:
            self.assertTrue(LandingMap._wheel(TrainingMap(self.bot), info, (676, 681), 3))
        self.move.assert_called_once_with((-1124, 756))
        self.assertEqual(scroll.call_count, 3)

    def detail_frames(self, player_x=1117):
        # 模拟到达城镇，地图放大两倍并平移，玩家图标保持原尺寸。
        base = self.island.copy()
        base[730:755, 1141:1168] = 45
        zoom = cv2.getRotationMatrix2D((1096, 681), 0, 2.)
        zoom[:, 2] += (37, -31)
        detail = cv2.warpAffine(base, zoom, (1920, 1080))
        player = (player_x, 701)
        cv2.circle(base, player, 9, (0, 230, 255), -1)
        projected = tuple(map(round, zoom @ [*player, 1]))
        cv2.circle(detail, projected, 9, (0, 230, 255), -1)
        return base, detail

    def pin_on_click(self, detail):
        marked = detail.copy()

        def click(*args, **kwargs):
            cv2.circle(marked, self.move.call_args.args[0], 7, (0, 230, 255), 3)

        self.bot.human_click.side_effect = click
        return marked

    def remark(self, route, *frames, area='就近房屋'):
        self.bot.capture_game_screen.side_effect = [(frame, self.info) for frame in frames]
        return TrainingMap(self.bot).remark(self.info, area, route)

    def test_already_near_only_roof_never_overlaps_player_on_overview(self):
        base = self.island.copy()
        base[730:755, 1141:1168] = 45
        cv2.circle(base, (1366, 338), 9, (0, 230, 255), -1)
        route = HouseRoute(coarse=True)
        self.assertIsNone(self.remark(route, base, base, base, base, area='加油站'))
        self.assertFalse(route.coarse)
        self.assertEqual(route.area, '加油站')
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12, 3, -3])
        self.bot.human_click.assert_not_called()

    def test_unconfirmed_initial_roof_never_clicks_yard_prop_or_icon(self):
        for obstacle in ('空地', '小道具', '白图标', '旧黄标'):
            with self.subTest(obstacle=obstacle):
                frame = self.island.copy()
                if obstacle in ('空地', '小道具'):
                    frame[672:692, 1089:1103] = 65
                    if obstacle == '小道具':
                        frame[679:683, 1094:1098] = self.island[681, 1096]
                elif obstacle == '白图标':
                    cv2.circle(frame, (1096, 681), 4, (255, 255, 255), -1)
                else:
                    frame[666:673, 1093:1100] = (0, 230, 255)
                route = HouseRoute(coarse=True)
                self.assertIsNone(self.remark(route, frame, frame, area='城镇房区'))
                self.assertIsNone(route.waypoint)
                self.bot.human_click.assert_not_called()

    def test_far_recheck_uses_the_previous_roof_without_zooming(self):
        route = HouseRoute(coarse=True)
        route.area, route.waypoint = '城镇房区', (647, 661)
        marked = self.pin_on_click(self.island)
        target = self.remark(route, self.island, self.island, marked)
        self.assertTrue(route.coarse)
        self.assertEqual(target.world, route.waypoint)
        self.move.assert_called_once_with((1077, 691))
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12])

    def test_far_recheck_keeps_verified_warehouse_pin_without_deleting_or_clicking(self):
        route = HouseRoute(coarse=True)
        route.area, route.waypoint = '训练仓库', (685, 706)
        pin, mask = self.bot._load_template_with_mask('image/target2.png')
        self.bot.radar_templates = [dict(template=pin, mask=mask)]
        marked = self.island.copy()
        marked[717:737, 1108:1124] = pin
        target = self.remark(route, marked, marked)
        self.assertEqual(target.world, route.waypoint)
        self.assertTrue(route.coarse)
        self.bot.human_key_tap.assert_not_called()
        self.bot.human_click.assert_not_called()

        # 第二帧黄标消失、位置错开或变成实心图标，均不能直接复用。
        wrong = self.island.copy()
        wrong[717:737, 1117:1133] = pin
        solid = self.island.copy()
        cv2.rectangle(solid, (1111, 721), (1120, 736), (0, 230, 255), -1)
        for other in (self.island, wrong, solid):
            self.assertIsNone(self.remark(route, marked, other))
        self.bot.human_click.assert_not_called()

    def test_obscured_far_roof_rechecks_zoom_without_claiming_arrival(self):
        route = HouseRoute(coarse=True)
        route.area, route.waypoint = '训练仓库', (685, 706)
        base = self.island.copy()
        base[730:755, 1141:1168] = 45
        zoom = cv2.getRotationMatrix2D((1115, 736), 0, 2.)
        detail = cv2.warpAffine(base, zoom, (1920, 1080))
        cv2.circle(base, (1170, 746), 9, (0, 230, 255), -1)
        cv2.circle(detail, (1225, 756), 9, (0, 230, 255), -1)
        base[731:741, 1110:1120] = 65
        marked = self.pin_on_click(detail)
        target = self.remark(route, base, detail, detail, marked, marked, base)
        self.assertIsNotNone(target)
        self.assertEqual(target.world, route.waypoint)
        self.assertTrue(route.coarse)
        self.assertEqual(route.excluded, [])
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12, 3, -3])
        np.testing.assert_allclose(self.move.call_args.args[0], (1115, 736), atol=1)

    def test_training_exhausted_recheck_recovers_only_original_target_with_backoff(self):
        self.assertTrue(self.replay(*self.success()))
        route = self.bot._training_route
        now = route.started
        self.assertTrue(route.follow(now + 7, None, True))
        self.assertFalse(route.follow(now + 15, None, False))
        route.marked(None, now + 16)
        route.marked(None, now + 20)
        self.assertFalse(route.due(now + 34.9))
        self.assertTrue(route.due(now + 35))
        self.assertFalse(route.follow(now + 35, 100, True))
        self.bot.capture_game_screen.side_effect = [(f, self.info) for f in self.success()]
        self.assertTrue(self.bot.prepare_training_map(route))
        self.assertTrue(route.active)
        self.assertEqual(route.waypoint, (666, 651))
        now = route.started
        self.assertFalse(route.follow(now + 8, None, False))
        self.assertFalse(route.due(now + 37))
        self.assertTrue(route.due(now + 38))
        route.marked(None, now + 38)
        self.assertFalse(route.due(now + 97))
        self.assertTrue(route.due(now + 98))
        route.marked(None, now + 98)
        self.assertFalse(route.due(now + 1000))

    def test_near_recheck_and_retry_reproject_original_roof_not_nearer_building(self):
        # 目标距玩家约 36 个底图像素，但同区另一栋和隔壁仓库都更近。
        base, detail = self.detail_frames(player_x=1112)
        view = self.bot.training_map_vision.locate(base, self.info)
        route = HouseRoute(coarse=True)
        route.area, route.waypoint = '城镇房区', (647, 661)
        self.assertNotEqual(view.select(route.area, min_distance=10)[1], route.waypoint)
        self.assertIsNone(self.remark(route, base, base, base, base))
        self.assertFalse(route.coarse)
        route.marked(None, 10.)
        self.assertEqual(route.remaining, 2)
        self.assertEqual(route.excluded, [])
        self.bot.human_click.assert_not_called()

        shifted = np.roll(base, (-15, 23), axis=(0, 1))
        marked = self.pin_on_click(detail)
        target = self.remark(route, shifted, detail, detail, marked, marked, shifted)
        anchors = [c.args[1] for c in self.wheel.call_args_list if c.args[2] > 0]
        self.assertEqual(anchors, [(657, 691), (680, 676)])
        self.assertEqual(target.world, (647, 661))
        np.testing.assert_allclose(self.move.call_args.args[0], (1095, 670), atol=1)
        route.marked(target, 14.)
        self.assertEqual(route.excluded, [(647, 661)])
        self.assertEqual(route.remaining, 1)

    def test_invalid_zoom_restores_without_marking_overview(self):
        base, detail = self.detail_frames()
        lost = detail.copy()
        lost[678:703, 1163:1188] = 45
        ambiguous = detail.copy()
        cv2.circle(ambiguous, (900, 420), 9, (0, 225, 225), -1)
        for reason, frame in [('未配准', self.blank), ('未放大', base), ('丢帧', None),
                              ('玩家丢失', lost), ('多个玩家', ambiguous)]:
            with self.subTest(reason=reason):
                self.wheel.reset_mock()
                self.bot.human_click.reset_mock()
                route = HouseRoute()
                route.area = '城镇房区'
                self.assertIsNone(self.remark(route, base, frame, base if frame is None else frame, base))
                self.bot.human_click.assert_not_called()
                self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12, 3, -3])
                self.assertEqual(route.excluded, [])
                self.assertEqual(route.remaining, 3)  # 由关图后的调用端统一计次。

    def test_failed_detail_closes_map_and_uses_one_attempt_per_call(self):
        route = HouseRoute()
        route.area = '城镇房区'
        for remaining in (2, 1, 0):
            self.bot.capture_game_screen.side_effect = [(self.island, self.info)] * 6
            self.assertTrue(self.bot.prepare_training_map(route))
            self.assertFalse(route.active)
            self.assertEqual(route.remaining, remaining)
            self.assertEqual(route.due(route.retry_at), remaining > 0)
            self.assertEqual(self.bot.human_key_tap.call_args.args, ('m',))
        self.bot.human_click.assert_not_called()
        self.assertEqual(route.excluded, [])

    def test_nearest_route_skips_old_roof_and_closer_other_area(self):
        route = HouseRoute()
        route.area = '城镇房区'
        route.waypoint = (666, 651)
        route.excluded.append(route.waypoint)
        base, detail = self.detail_frames()
        view = self.bot.training_map_vision.locate(base, self.info)
        self.assertEqual(view.select('就近房屋', route.excluded)[0], '训练仓库')
        marked = self.pin_on_click(detail)
        target = self.remark(route, base, detail, detail, marked, marked, base)
        self.assertEqual(target.world, (647, 661))
        self.assertEqual(self.wheel.call_args_list[1].args[1], (657, 691))
        self.bot.human_click.assert_called_once_with(move=False, button='right')

    def test_lost_player_during_click_verification_cancels_detail(self):
        base, detail = self.detail_frames()
        hover = detail.copy()
        hover[678:703, 1163:1188] = 45
        self.assertIsNone(self.remark(HouseRoute(), base, detail, hover, detail, base))
        self.bot.human_click.assert_not_called()
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12, 3, -3])

    def test_no_roof_does_not_click_projected_coordinate_or_another_house(self):
        base, detail = self.detail_frames()
        detail[638:670, 1119:1145] = 45
        route = HouseRoute()
        route.area, route.waypoint = '城镇房区', (666, 651)
        self.assertIsNone(self.remark(route, base, detail, detail, base))
        self.bot.human_click.assert_not_called()
        self.assertEqual(route.excluded, [])
        self.assertEqual(route.waypoint, (666, 651))

    def test_unknown_screen_without_cursor_never_scrolls_back_on_ground(self):
        self.visible.return_value = False
        self.assertIsNone(self.remark(HouseRoute(), self.island, self.blank, self.blank))
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12, 3])
        self.bot.human_click.assert_not_called()

    def test_focus_lost_after_zoom_prevents_click_and_restore_input(self):
        def scroll(info, anchor, steps):
            if steps > 0:
                self.bot._ground_input_allowed.return_value = False
            return True
        self.wheel.side_effect = scroll
        self.assertIsNone(self.remark(HouseRoute(), self.island))
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12, 3])
        self.bot.human_click.assert_not_called()

    def test_unrestored_zoom_does_not_activate_route(self):
        base, detail = self.detail_frames()
        marked = self.pin_on_click(detail)
        self.assertIsNone(self.remark(HouseRoute(), base, detail, detail, marked, marked, marked))
        self.bot.human_click.assert_called_once_with(move=False, button='right')

    def pinned_detail_frames(self):
        pin, mask = self.bot._load_template_with_mask('image/target2.png')
        self.bot.radar_templates = [dict(template=pin, mask=mask)]
        base, detail = self.detail_frames()
        # 放大时地形平移，图钉尺寸不随地图变化。
        base[662:682, 1089:1105] = pin
        detail[631:651, 1126:1142] = pin
        return base, detail

    def test_near_initial_pin_still_on_roof_after_delete_resumes_following(self):
        self.assertTrue(self.replay(*self.success()))
        route = self.bot._training_route
        now = route.started
        self.assertTrue(route.follow(now + 1, 55, True, aligned=False))
        self.assertFalse(route.follow(now + 2, 55, True, aligned=False))
        base, detail = self.pinned_detail_frames()
        frames = (base, base, detail, detail, base, base)
        self.bot.capture_game_screen.side_effect = [(f, self.info) for f in frames]
        self.assertTrue(self.bot.prepare_training_map(route))
        self.assertEqual(self.bot.human_click.call_count, 1)  # 只有初标需要右键。
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12, -12, 3, -3])
        self.assertFalse(route.coarse)
        self.assertTrue(route.active)
        self.assertTrue(route.follow(route.started + 1, 55, True, aligned=False))
        self.assertIsNone(route.near_since)
        self.assertEqual(route.excluded, [(666, 651)])

    def test_detail_pin_requires_confirmed_initial_mark_and_matching_views(self):
        base, detail = self.pinned_detail_frames()
        clear, clean_detail = self.detail_frames()
        shifted = clean_detail.copy()
        shifted[631:651, 1135:1151] = detail[631:651, 1126:1142]
        route = HouseRoute()
        route.area, route.waypoint = '城镇房区', (666, 651)
        # 只选中过候选屋顶、未确认过初标的路线不能认领旧标。
        self.assertIsNone(self.remark(route, base, detail, detail, base))
        self.assertTrue(self.replay(*self.success()))
        route = self.bot._training_route
        route.follow(route.started + 1, 55, True)
        route.follow(route.started + 2, 55, True)
        for before, zoomed, restored in ((clear, detail, base), (base, shifted, base),
                                         (base, detail, clear), (base, detail, detail)):
            self.assertIsNone(self.remark(route, before, zoomed, zoomed, restored))
        self.assertEqual(self.bot.human_click.call_count, 1)
        self.assertEqual(route.excluded, [])

    def test_training_route_reopens_and_marks_one_zoomed_roof_after_arrival(self):
        self.assertTrue(self.replay(*self.success()))
        route = self.bot._training_route
        now = route.started
        self.assertTrue(route.follow(now + 1, 115, True))
        self.assertTrue(route.follow(now + 3, 55, True))
        self.assertFalse(route.follow(now + 4, 51, True))
        self.assertTrue(route.due(now + 4))
        self.assertFalse(route.coarse)
        self.assertEqual(route.remaining, 3)
        base, detail = self.detail_frames()
        marked = self.pin_on_click(detail)
        frames = (self.blank, base, base, detail, detail, marked, marked, base, base)
        self.bot.capture_game_screen.side_effect = [(f, self.info) for f in frames]
        self.assertTrue(self.bot.prepare_training_map(route))
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12, -12, 3, -3])
        self.assertEqual(self.bot.human_click.call_count, 2)
        self.assertEqual(self.wheel.call_args_list[2].args[1], (676, 681))
        np.testing.assert_allclose(self.move.call_args.args[0], (1133, 650), atol=1)
        self.assertTrue(route.active)
        self.assertEqual(route.area, '城镇房区')
        self.assertEqual(route.excluded, [(666, 651)])
        self.assertEqual(route.remaining, 2)

    def test_crosshair_overlay_does_not_block_right_click(self):
        hover = self.island.copy()
        cv2.drawMarker(hover, (1096, 681), (255, 255, 255), cv2.MARKER_CROSS, 86, 3)
        self.assertTrue(self.replay(self.island, self.island, hover, self.marked, self.marked))
        self.bot.human_click.assert_called_once_with(move=False, button='right')
        self.assertTrue(self.bot._training_route.active)

    def test_no_new_yellow_pin_disables_old_compass(self):
        self.assertTrue(self.replay(*([self.island] * 9)))
        self.assertFalse(self.bot._training_route.active)
        route = self.bot._training_route
        self.assertEqual(route.remaining, 2)
        self.assertFalse(route.due(route.retry_at - .1))
        self.assertTrue(route.due(route.retry_at))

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

    def test_fixed_area_can_mark_registered_roof_without_player(self):
        island = self.island.copy()
        island[730:755, 1141:1168] = 45
        self.assertIsNone(self.bot.training_map_vision.locate(island, self.info).player)
        marked = island.copy()
        cv2.circle(marked, (1096, 674), 6, (0, 230, 255), 3)
        self.assertTrue(self.replay(island, island, island, marked, marked))
        self.bot.human_click.assert_called_once_with(move=False, button='right')
        self.assertTrue(self.bot._training_route.active)
        self.assertEqual(self.bot._training_route.waypoint, (666, 651))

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

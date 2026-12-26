"""离线地图回放，不发送系统键鼠输入。"""
import math
from pathlib import Path
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np

from core.landing_map import House, HouseRoute, LandingMap, choose_house, zoom_ratio
from core.map_vision import player_position


class VisionTests(unittest.TestCase):
    def test_zoom_and_house_on_real_map_with_shifted_anchor(self):
        image = cv2.imread(str(Path(__file__).resolve().parents[1] / 'image' / 'map.png'))
        base = cv2.resize(image, (1080, 1080))
        origin, current = (302, 627), (512, 490)
        for ratio in (1.5, 3.1, 5.8):
            with self.subTest(ratio=ratio):
                matrix = cv2.getRotationMatrix2D(origin, 0, ratio)
                matrix[:, 2] += np.subtract(current, origin)
                detail = cv2.warpAffine(base, matrix, (1080, 1080))
                full = base.copy()
                for image, xy in ((full, origin), (detail, current)):
                    cv2.circle(image, xy, 10, (0, 230, 255), -1)
                self.assertEqual(player_position(detail), current)
                scale = zoom_ratio(full, origin, detail, current)
                self.assertAlmostEqual(scale, ratio, delta=.25)
                target = choose_house(detail, current, origin, scale, [], [origin])
                self.assertIsNotNone(target)
                self.assertGreaterEqual(math.dist(target.world, origin), 8)
                self.assertGreaterEqual(math.dist(target.pixel, current), 32)

    def _zoom_pair_with_pin(self, ratio, *, unrelated=False):
        image = cv2.imread(str(Path(__file__).resolve().parents[1] / 'image' / 'map.png'))
        base = cv2.resize(image, (1080, 1080))
        player, current = (302, 627), (512, 490)
        anchor = (710, 460) if unrelated else player
        matrix = cv2.getRotationMatrix2D(anchor, 0, ratio)
        matrix[:, 2] += np.subtract(current, anchor)
        zoomed = cv2.warpAffine(base, matrix, (1080, 1080))
        # 图标大小不变，原标点相对玩家的位移随地形放大。
        for frame, center, scale in ((base, player, 1), (zoomed, current, ratio)):
            x, y = center
            pin = (x + round(22 * scale), y - round(12 * scale))
            cv2.circle(frame, center, 10, (0, 230, 255), -1)
            cv2.circle(frame, pin, 6, (0, 230, 255), 3)
        return base, player, zoomed, current

    def test_high_zoom_ratio_with_displaced_pin(self):
        for ratio in (12.5, 16):
            with self.subTest(ratio=ratio):
                base, player, zoomed, current = self._zoom_pair_with_pin(ratio)
                actual = zoom_ratio(base, player, zoomed, current)
                self.assertIsNotNone(actual)
                self.assertAlmostEqual(actual, ratio, delta=ratio * .05)

    def test_zoom_ratio_rejects_unrelated_terrain_and_pan_with_pin(self):
        for ratio, unrelated in ((16, True), (1, False)):
            with self.subTest(ratio=ratio, unrelated=unrelated):
                frames = self._zoom_pair_with_pin(ratio, unrelated=unrelated)
                self.assertIsNone(zoom_ratio(*frames))

    def test_high_zoom_accepts_warehouse_roofs_not_nearer_specks(self):
        detail = np.zeros((1080, 1080, 3), np.uint8)
        for x, y, w, h in [(640, 536, 7, 8), (652, 536, 6, 7),
                           (458, 664, 74, 46), (550, 666, 80, 44)]:
            detail[y:y+h, x:x+w] = (110, 191, 210)
        house = choose_house(detail, (500, 540), (620, 638), 16, [], [(629, 636)])
        self.assertIsNotNone(house)
        self.assertIn(house.pixel, [(494, 686), (590, 688)])

    def test_clear_single_roof_beats_specks_and_left_pair_remains_available(self):
        # 同一视野里，最近的几片亮斑不是房屋；上方独栋没有点库记录或邻楼。
        detail = np.zeros((1080, 1080, 3), np.uint8)
        for x, y, w, h in [(378, 584, 7, 4), (365, 588, 6, 6), (380, 594, 7, 4),
                           (466, 399, 33, 23), (143, 659, 26, 18), (168, 677, 25, 17)]:
            detail[y-h//2:y-h//2+h, x-w//2:x-w//2+w] = (110, 191, 210)
        args = detail, (471, 619), (461, 594), 7.93, []
        upper = choose_house(*args, [(461, 592)])
        self.assertEqual(upper.pixel, (466, 399))
        self.assertEqual(choose_house(*args, [upper.world]).pixel, (168, 677))
        detail[:, :300] = 0
        self.assertIsNone(choose_house(*args, [upper.world]))

    def test_zoomed_nearby_roofs_are_not_all_excluded_by_the_area_pin(self):
        # 演示里两栋楼相距约四个全图像素，不能把整片房区当作同一旧标。
        detail = np.zeros((900, 900, 3), np.uint8)
        for x, y in [(545, 592), (595, 629), (250, 440)]:
            detail[y-16:y+17, x-24:x+25] = (110, 191, 210)
        args = detail, (611, 595), (460, 594), 16, []
        first = choose_house(*args, [(460, 594)])
        self.assertEqual(first.pixel, (595, 629))
        self.assertEqual(choose_house(*args, [first.world]).pixel, (545, 592))
        self.assertEqual(choose_house(detail, (595, 630), *args[2:], []).pixel, (545, 592))

    def test_isolated_rotated_warehouse_at_full_zoom(self):
        detail = np.zeros((1080, 1080, 3), np.uint8)
        poly = cv2.boxPoints(((472, 207), (57, 31), 19)).astype(np.int32)
        cv2.fillConvexPoly(detail, poly, (110, 191, 210))
        house = choose_house(detail, (482, 647), (461, 594), 16, [], [(461, 592)])
        self.assertLess(math.dist(house.pixel, (472, 207)), 2)

    def test_blue_zone_roof_requires_blue_terrain_not_just_blue_text(self):
        detail = np.zeros((600, 600, 3), np.uint8)
        detail[160:179, 290:317] = (215, 183, 174)
        args = detail, (300, 360), (461, 594), 8, [], []
        self.assertIsNone(choose_house(*args))
        detail[detail[:, :, 0] == 0] = (140, 74, 45)
        self.assertEqual(choose_house(*args).pixel, (303, 169))

    def test_unchanged_textured_map_is_not_a_zoom(self):
        image = np.zeros((400, 400, 3), np.uint8)
        cv2.rectangle(image, (110, 90), (290, 310), (110, 191, 210), -1)
        self.assertIsNone(zoom_ratio(image, (200, 200), image.copy(), (200, 200)))

    def test_known_houses_without_zoomed_roofs_are_not_detail_targets(self):
        image = np.zeros((300, 300, 3), np.uint8)
        points = [dict(x=x, y=150, kind=kind, id=x) for x, kind in
                  [(190, 'bp'), (192, 'toilet'), (194, 'exp'), (201, 'house'), (225, 'house')]]
        origin = (150, 150)
        self.assertIsNone(zoom_ratio(image, origin, image, origin))
        self.assertIsNone(choose_house(image, origin, origin, 2, points, []))
        self.assertIsNone(choose_house(image, origin, origin, 1, points, [(204, 150)]))
        self.assertIsNone(choose_house(image, origin, origin, 1, points[:3], []))

    def test_single_roof_road_and_white_text_not_a_compound(self):
        image = np.zeros((300, 300, 3), np.uint8)
        image[155:160, 200:205] = (110, 191, 210)
        image[165:168, 90:240] = (110, 191, 210)
        image[130:135, 196:206] = 240
        origin = (150, 150)
        self.assertIsNone(choose_house(image, origin, origin, 3, [], []))
        image[139:144, 204:213] = (110, 191, 210)
        target = choose_house(image, origin, origin, 3, [], [])
        self.assertIn(target.pixel, [(202, 157), (208, 141)])


def draw_offset_player(frame, center, *, dx=-5, radius=8, digit=False):
    x, y = center
    ring = (x + dx, y - 12)
    yellow = (0, 230, 245)
    cv2.circle(frame, ring, 6, yellow, 2)
    if digit:
        cv2.putText(frame, '2', (ring[0] - 3, ring[1] + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (255, 255, 255), 2)
    cv2.circle(frame, center, radius, yellow, -1)


class NumberedPlayerTests(unittest.TestCase):
    def _split_player_frame(self, center):
        frame = np.zeros((80, 100, 3), np.uint8)
        cv2.circle(frame, center, 9, (0, 230, 245), -1)
        # 顶部约 1/4 处切断两行，留下 19×13 的主体，宽高比超过 1.25。
        y = center[1]
        frame[y-5:y-3] = 0
        return frame

    def test_split_player_disk_locates_original_center(self):
        center = (36, 48)
        frame = self._split_player_frame(center)
        actual = player_position(frame)
        self.assertIsNotNone(actual)
        self.assertLessEqual(math.dist(actual, center), 2, actual)

    def test_split_player_disk_and_second_player_are_ambiguous(self):
        frame = self._split_player_frame((36, 48))
        cv2.circle(frame, (75, 40), 9, (0, 230, 245), -1)
        self.assertIsNone(player_position(frame))

    def test_flat_rectangle_is_not_a_player(self):
        frame = np.zeros((80, 100, 3), np.uint8)
        frame[45:58, 27:46] = (0, 230, 245)
        self.assertIsNone(player_position(frame))

    def test_hollow_pin_is_not_a_player(self):
        frame = np.zeros((80, 100, 3), np.uint8)
        cv2.circle(frame, (36, 40), 8, (0, 230, 245), 2)
        cv2.line(frame, (36, 48), (36, 55), (0, 230, 245), 2)
        self.assertIsNone(player_position(frame))

    def test_offset_number_ring_locates_disk_center(self):
        center = (36, 48)
        for dx, radius in ((-5, 8), (-4, 9)):
            for digit in (False, True):
                frame = np.zeros((80, 100, 3), np.uint8)
                draw_offset_player(frame, center, dx=dx, radius=radius, digit=digit)
                mirrored = (frame.shape[1] - 1 - center[0], center[1])
                for image, expected in ((frame, center), (cv2.flip(frame, 1), mirrored)):
                    with self.subTest(dx=dx, radius=radius, digit=digit, expected=expected):
                        actual = player_position(image)
                        self.assertIsNotNone(actual)
                        self.assertLessEqual(math.dist(actual, expected), 1.5, actual)

    def test_detached_side_arc_outside_disk_bounds(self):
        frame = np.zeros((80, 100, 3), np.uint8)
        draw_offset_player(frame, (36, 48))
        # 局部遮挡让左侧弧线脱离主体，不能把剩下的半环当作完整宽度。
        frame[27:34, 27:30] = 0
        frame[37:45, 23:30] = 0
        self.assertEqual(player_position(frame), (36, 48))
        self.assertEqual(player_position(cv2.flip(frame, 1)), (63, 48))

    def test_offset_number_ring_and_second_player_are_ambiguous(self):
        frame = np.zeros((80, 100, 3), np.uint8)
        draw_offset_player(frame, (25, 48), digit=True)
        cv2.circle(frame, (75, 40), 9, (0, 230, 245), -1)
        self.assertIsNone(player_position(frame))

    def test_offset_number_ring_over_square_is_not_a_player(self):
        frame = np.zeros((80, 80, 3), np.uint8)
        cv2.circle(frame, (35, 28), 6, (0, 230, 245), 2)
        cv2.rectangle(frame, (32, 32), (48, 48), (0, 230, 245), -1)
        self.assertIsNone(player_position(frame))

    def test_numbered_ring_touching_player_is_not_a_pin(self):
        from core.map_vision import player_position
        # 现场 20×30 二值轮廓，每行 20 位，不保留地图或游戏画面。
        rows = [15360, 65280, 115584, 229824, 458976, 393312, 393312, 917616, 393328, 131168,
                131168, 65760, 36800, 131056, 65528, 65532, 131070, 262143, 262143, 262143,
                261375, 261375, 262143, 262143, 131070, 131070, 65532, 32760, 16368, 4064]
        mask = (np.array(rows)[:, None] >> np.arange(19, -1, -1)) & 1
        frame = np.zeros((100, 100, 3), np.uint8)
        frame[20:50, 30:50][mask.astype(bool)] = (0, 230, 245)
        self.assertEqual(player_position(frame), (39.5, 39.5))
        cv2.circle(frame, (75, 75), 9, (0, 230, 245), -1)
        self.assertIsNone(player_position(frame))

    def test_split_number_ring_attached_to_player_disk(self):
        rows = [1024, 15584, 28784, 57400, 49176, 98332, 98332, 229404, 98332, 98332, 49176,
                57400, 28720, 30816, 14336, 6144, 3968, 3840, 8160, 32760, 65532, 131068,
                131070, 262142, 262143, 261631, 260351, 260351, 262143, 262142, 262142,
                131068, 65528, 32752, 16352, 3584]
        mask = (np.array(rows)[:, None] >> np.arange(17, -1, -1)) & 1
        frame = np.zeros((100, 100, 3), np.uint8)
        frame[10:46, 15:33][mask.astype(bool)] = (0, 220, 240)
        self.assertEqual(player_position(frame), (23.5, 36.5))
        cv2.circle(frame, (75, 75), 9, (0, 220, 240), -1)
        self.assertIsNone(player_position(frame))

    def test_stacked_empty_rings_are_not_a_player(self):
        from core.map_vision import player_position
        frame = np.zeros((80, 80, 3), np.uint8)
        for y in (20, 36):
            cv2.circle(frame, (35, y), 8, (0, 230, 245), 2)
        self.assertIsNone(player_position(frame))


class MapReplayTests(unittest.TestCase):
    def setUp(self):
        bot = self.bot = Mock(MAP_SIZE=1080, target_points=[])
        bot._ground_input_allowed.return_value = bot._wait_while_running.return_value = True
        bot.check_interrupt.return_value = False
        bot.find_image.side_effect = lambda frame, name: (bool(frame[0, 0, 0]), 1, None)
        self.info = {'map_offset': (420, 0)}
        self.ground = np.zeros((1080, 1920, 3), np.uint8)
        self.base = self.ground.copy()
        self.base[0, 0] = 255
        cv2.circle(self.base, (960, 540), 10, (0, 230, 255), -1)
        self.detail = self.base.copy()
        self.detail[538:544, 1050:1056] = (110, 191, 210)
        self.detail[543:549, 1064:1072] = (110, 191, 210)
        self.flow = LandingMap(bot)
        self.wheel = self.enterContext(patch.object(self.flow, '_wheel', return_value=True))
        self.enterContext(patch('core.landing_map.zoom_ratio', return_value=3))
        self.enterContext(patch('builtins.print'))

    def replay(self, *frames):
        self.bot.capture_game_screen.side_effect = [(frame, self.info) for frame in frames]
        return self.flow.remark(HouseRoute((540, 540)))

    def test_damage_on_own_map_closes_before_delete_or_click(self):
        hit = self.base.copy()
        hit[1030:1050, 754:1024] = 240
        hit[1030:1050, 1024:1090] = (4, 0, 233)
        self.flow.watch_damage = True
        self.assertIsNone(self.replay(self.ground, self.base, hit, hit))
        self.assertTrue(self.flow.interrupted)
        self.assertEqual(self.bot._ground_press.call_args_list, [call('m'), call('m')])
        self.bot._click_verified_action.assert_not_called()

    def test_damage_on_manual_map_never_toggles_or_clicks(self):
        self.flow.watch_damage = True
        self.base[1030:1050, 754:1024] = 240
        self.base[1030:1050, 1024:1090] = (4, 0, 233)
        self.assertIsNone(self.replay(self.base))
        self.bot._ground_press.assert_not_called()
        self.bot._click_verified_action.assert_not_called()

    def test_jump_pin_on_overview_requires_new_yellow_without_wheel_or_delete(self):
        marked = self.base.copy()
        cv2.circle(marked, (1040, 533), 6, (0, 230, 255), 3)
        self.bot.capture_game_screen.side_effect = [(f, self.info) for f in (self.base, marked, *([marked]*4))]
        self.assertTrue(self.flow.mark_jump(self.info, (620, 540)))
        self.assertFalse(self.flow.mark_jump(self.info, (620, 540)))
        self.wheel.assert_not_called()
        self.bot._ground_press.assert_not_called()

    def test_lost_distant_pin_only_recovers_approach_without_zoom(self):
        route = HouseRoute.from_jump((620, 540), 0)
        self.assertFalse(route.follow(8, None, False))
        self.assertTrue(route.coarse)
        marked = self.base.copy()
        cv2.circle(marked, (1040, 533), 6, (0, 230, 255), 3)
        self.bot.capture_game_screen.side_effect = [(f, self.info) for f in (self.base, self.base, marked, marked)]
        self.assertEqual(self.flow.remark(route).world, (620, 540))
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12])

    def test_recovering_distant_pin_uses_post_delete_baseline(self):
        route = HouseRoute.from_jump((620, 540), 0)
        self.assertFalse(route.follow(8, None, False))
        marked = self.base.copy()
        cv2.circle(marked, (1040, 533), 6, (0, 230, 255), 3)
        self.bot.capture_game_screen.side_effect = [(f, self.info) for f in
            (marked, marked, self.base, marked, marked)]
        self.assertEqual(self.flow.remark(route).world, (620, 540))
        self.bot._click_verified_action.assert_called_once()
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12])

    def test_open_delete_zoom_confirm_restore_close(self):
        self._assert_zoom_and_mark()

    def test_pin_over_split_disk_zooms_at_verified_jump(self):
        # 全图上的图钉压住圆盘顶部，放大后能够分开。先核实圆盘再删标。
        self.base[520:560, 930:990] = 0
        cv2.circle(self.base, (962, 541), 9, (0, 230, 255), -1)
        cv2.circle(self.base, (960, 528), 6, (0, 230, 255), 1)
        self.base[536:538, 940:980] = 0
        self._assert_zoom_and_mark()

    def test_lower_arc_and_pale_center_allow_zoom_then_verified_mark(self):
        self.base[520:560, 930:990] = 0
        disk = self.base[531:549, 951:969]
        y, x = np.ogrid[:18, :18]
        mask = (x-8.5)**2 + (y-8.5)**2 <= 81
        disk[mask] = (0, 225, 240)
        disk[13:15][mask[13:15]] = (0, 96, 103)
        disk[8:10, 8:10] = (145, 215, 225)
        self.base[528:530, 963:967] = (0, 225, 240)
        self._assert_zoom_and_mark()

    def test_failed_overview_preserves_jump_and_schedules_one_recheck(self):
        route = HouseRoute.from_jump((540, 540), 0)
        self.assertTrue(route.follow(0, 28, True))
        self.assertFalse(route.follow(.7, 28, True))
        blank = self.base.copy()
        blank[500:580, 920:1000] = 0
        self.bot.capture_game_screen.return_value = (blank, self.info)
        for now in (1, 4, 7, 22):
            self.assertTrue(route.due(now))
            self.assertIsNone(self.flow.remark(route))
            route.marked(None, now)
            self.assertFalse(route.active)
            if now == 7:
                self.assertFalse(route.due(21.9))
        self.assertFalse(route.due(1000))
        self.assertFalse(route.visual_fallback)
        self.assertEqual(route.waypoint, (540, 540))
        self.assertNotIn(call('delete'), self.bot._ground_press.call_args_list)
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12]*4)
        self.bot._click_verified_action.assert_not_called()

    def test_open_walk_recheck_zooms_on_new_position_and_resumes_verified_roof(self):
        route = HouseRoute.from_jump((420, 440), 0, solo=True)
        route.follow(0, 28, True)
        route.follow(.7, 28, True)
        for now in (1, 4, 7, 10):
            route.overview_failed = True
            route.marked(None, now, map_retry=True)
        self.assertTrue(route.visual_fallback)
        for n in range(1, 12):
            self.assertFalse(route.walked_open_lane(10+n*.25, .25))
        self.assertTrue(route.walked_open_lane(13, .25))
        self.assertFalse(route.due(13.3))
        self.assertTrue(route.due(13.4))
        marked = self.detail.copy()
        cv2.circle(marked, (1053, 539), 7, (0, 245, 245), 3)
        self.bot.capture_game_screen.side_effect = [(f, self.info) for f in
            (self.base, self.base, self.detail, marked, marked, self.base)]
        route.marked(self.flow.remark(route), 14, map_retry=True)
        self.assertIn(call(self.info, (540, 540), 6), self.wheel.call_args_list)
        self.assertTrue(route.active)
        self.assertTrue(route.has_detail)
        self.assertFalse(route.visual_fallback)
        self.assertNotEqual(route.waypoint, (420, 440))

    def test_solo_last_map_input_failure_cannot_reuse_previous_overview_miss(self):
        route = HouseRoute.from_jump((540, 540), 0, solo=True)
        route.follow(0, 28, True)
        route.follow(.7, 28, True)
        blank = self.base.copy()
        blank[500:580, 920:1000] = 0
        self.bot.capture_game_screen.return_value = (blank, self.info)
        for now in (1, 4, 7):
            route.marked(self.flow.remark(route), now, map_retry=True)
            self.assertFalse(route.visual_fallback)
        self.assertTrue(route.overview_failed)
        self.wheel.return_value = False
        route.marked(self.flow.remark(route), 10, map_retry=True)
        self.assertFalse(route.visual_fallback)
        self.assertFalse(route.due(1000))
        self.bot._click_verified_action.assert_not_called()

    def test_recheck_finds_overlapping_jump_and_resumes_only_on_new_roof_pin(self):
        route = HouseRoute.from_jump((540, 540), 0)
        route.follow(0, 28, True)
        route.follow(.7, 28, True)
        ambiguous = self.base.copy()
        cv2.circle(ambiguous, (1050, 520), 10, (0, 220, 255), -1)
        self.bot.capture_game_screen.return_value = (ambiguous, self.info)
        for now in (1, 4, 7):
            route.marked(self.flow.remark(route), now)
        self.assertNotIn(call('delete'), self.bot._ground_press.call_args_list)
        self.assertTrue(route.due(22))
        marked = self.detail.copy()
        cv2.circle(marked, (1053, 539), 7, (0, 245, 245), 3)
        self.bot.capture_game_screen.side_effect = [(f, self.info) for f in
            (self.base, self.base, self.detail, marked, marked, self.base)]
        route.marked(self.flow.remark(route), 23)
        self.assertIn(call(self.info, (540, 540), 6), self.wheel.call_args_list)
        self.assertFalse(route.coarse)
        self.assertTrue(route.active)
        self.assertNotEqual(route.waypoint, (540, 540))
        self.bot._click_verified_action.assert_called_once()

    def test_offset_number_ring_allows_zoom_and_mark(self):
        for frame in (self.base, self.detail):
            cv2.circle(frame, (960, 540), 10, (0, 0, 0), -1)
            draw_offset_player(frame, (960, 540), digit=True)
        self._assert_zoom_and_mark()

    def _assert_zoom_and_mark(self):
        marked = self.detail.copy()
        def click(action, info, verify, *, button, direct):
            self.assertTrue(direct)
            self.assertEqual(button, 'right')
            self.assertEqual(verify(self.detail, info), action)
            changed = self.detail.copy()
            changed[495:585, 1010:1090] = 160
            self.assertIsNone(verify(changed, info))
            self.assertIsNone(verify(self.ground, info))
            cv2.circle(marked, tuple(map(int, action[1])), 7, (0, 245, 245), 3)
            return True
        self.bot._click_verified_action.side_effect = click
        result = self.replay(self.ground, self.base, self.base, self.detail, marked, marked, self.base)
        self.assertIsNotNone(result)
        self.assertEqual(self.bot._ground_press.call_args_list, [call('m'), call('delete'), call('m')])
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12, 6, -12])
        self.assertEqual(self.wheel.call_args_list[1].args[1], (540, 540))

    def test_lost_detail_recovers_overview_but_never_marks_a_region_as_a_roof(self):
        self.bot.target_points = [dict(x=620, y=540, kind='house', id=1)]
        marked = self.base.copy()
        cv2.circle(marked, (1040, 533), 6, (0, 230, 255), 3)
        with patch('logic.solo.cursor_visible', return_value=True):
            result = self.replay(self.base, self.base, self.ground, self.ground, self.base, marked, marked)
        self.assertIsNone(result)
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12, 6, -3, -3])
        self.bot._click_verified_action.assert_not_called()

    def test_lost_detail_without_cursor_never_scrolls_on_ground(self):
        with patch('logic.solo.cursor_visible', return_value=False):
            self.assertIsNone(self.replay(self.base, self.base, self.ground, self.ground, self.ground))
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list], [-12, 6])
        self.bot._click_verified_action.assert_not_called()

    def test_click_without_new_pin_is_not_success(self):
        self.assertIsNone(self.replay(self.base, self.base, self.detail, *([self.detail]*4), self.base))
        self.bot._click_verified_action.assert_called_once()
        self.assertEqual(self.bot._ground_press.call_args_list, [call('delete'), call('m')])

    def test_ambiguous_player_does_not_click(self):
        cv2.circle(self.base, (1050, 520), 10, (0, 220, 255), -1)
        self.assertIsNone(self.replay(self.base, self.base, self.base))
        self.bot._click_verified_action.assert_not_called()
        self.bot._ground_press.assert_called_once_with('m')

    def test_no_map_no_delete_or_scroll(self):
        self.assertIsNone(self.replay(*([self.ground]*7)))
        self.bot._ground_press.assert_called_once_with('m')
        self.wheel.assert_not_called()
        self.bot._click_verified_action.assert_not_called()

    def test_zoom_uses_original_pin_not_nearby_player(self):
        route = HouseRoute.from_jump((554, 531), 0)
        self.bot.capture_game_screen.side_effect = [(f, self.info) for f in
            (self.base, self.base, self.detail, self.detail, self.detail, self.detail, self.detail, self.base)]
        self.flow.remark(route)
        self.assertEqual(self.wheel.call_args_list[1], call(self.info, (554, 531), 6))

    def test_failed_detail_zooms_back_off_then_recheck_jump_once(self):
        route = HouseRoute.from_jump((554, 531), 0)
        self.assertTrue(route.follow(0, 26, True))
        self.assertFalse(route.follow(.7, 26, True))
        self.bot.capture_game_screen.return_value = (self.base, self.info)
        with patch('core.landing_map.zoom_ratio', return_value=None):
            for now in (1, 4, 7):
                self.assertTrue(route.due(now))
                self.assertIsNone(self.flow.remark(route))
                route.marked(None, now)
            self.assertFalse(route.due(10))
            self.assertTrue(route.due(22))
            self.assertTrue(route.coarse)
            for now in (22, 25, 28):
                self.assertTrue(route.due(now))
                self.assertIsNone(self.flow.remark(route))
                route.marked(None, now)
        self.assertFalse(route.due(1000))
        self.assertFalse(route.active)
        self.bot._click_verified_action.assert_not_called()
        self.assertEqual([c.args[2] for c in self.wheel.call_args_list if c.args[2] > 0],
                         [6, 4, 3, 5, 4, 3])

    def test_smaller_zoom_must_confirm_new_pin_before_following(self):
        route = HouseRoute.from_jump((554, 531), 0)
        self.assertTrue(route.follow(0, 26, True))
        self.assertFalse(route.follow(.7, 26, True))
        self.bot.capture_game_screen.return_value = (self.base, self.info)
        self.assertIsNone(self.flow.remark(route))  # 能定位但没有屋顶
        route.marked(None, 1)
        self.assertFalse(route.follow(2, 38, True))
        marked = self.detail.copy()
        cv2.circle(marked, (1053, 539), 7, (0, 245, 245), 3)
        self.bot.capture_game_screen.side_effect = [(f, self.info) for f in
            (self.base, self.base, self.detail, marked, marked, self.base)]
        target = self.flow.remark(route)
        self.assertIsNotNone(target)
        self.assertIn(call(self.info, (554, 531), 4), self.wheel.call_args_list)
        route.marked(target, 5)
        self.assertTrue(route.follow(6, 80, True))
        self.assertFalse(route.coarse)

    def test_wheel_tolerates_small_cursor_rounding(self):
        self.bot.convert_to_screen.return_value = (950, 520)
        with patch('core.landing_map.win32api.SetCursorPos'), patch('win32gui.GetCursorPos', return_value=(951, 519)), \
                patch('core.landing_map.win32api.mouse_event') as wheel:
            self.assertTrue(LandingMap(self.bot)._wheel(self.info, (530, 520), 3))
        self.assertEqual(wheel.call_count, 3)

    def test_blocked_delete_preserves_pin_without_detail_or_click(self):
        self.bot._ground_press.return_value = False
        self.assertIsNone(self.replay(self.base, self.base, self.base))
        self.wheel.assert_called_once_with(self.info, (540, 540), -12)
        self.bot._click_verified_action.assert_not_called()

    def test_wheel_refuses_to_zoom_if_cursor_missed_pin(self):
        self.bot.convert_to_screen.return_value = (950, 520)
        with patch('core.landing_map.win32api.SetCursorPos'), patch('win32gui.GetCursorPos', return_value=(946, 520)), \
                patch('core.landing_map.win32api.mouse_event') as wheel:
            self.assertFalse(LandingMap(self.bot)._wheel(self.info, (530, 520), 3))
        wheel.assert_not_called()

    def test_wheel_stops_on_focus_loss(self):
        self.bot._ground_input_allowed.side_effect = [True, True, False]
        self.bot.convert_to_screen.return_value = (920, 500)
        with patch('core.landing_map.win32api.SetCursorPos'), patch('win32gui.GetCursorPos', return_value=(920, 500)), \
                patch('core.landing_map.win32api.mouse_event') as wheel:
            self.assertFalse(LandingMap(self.bot)._wheel(self.info, (500, 500), -12))
            wheel.assert_called_once()
            self.assertEqual(wheel.call_args.args[3], -120)


class HouseRouteTests(unittest.TestCase):
    def test_half_lap_earns_time_but_jitter_does_not(self):
        from core.landing_map import EntranceSearch
        search = EntranceSearch(0.)
        for t, angle in enumerate(range(0, 181, 6)):
            a = math.radians(angle)
            search.step(t, 1920, 1080, 960, None, None, (12*math.cos(a), -12*math.sin(a)))
        deadline = search.deadline
        self.assertGreater(deadline, 45)
        for t in range(31, 45):
            search.step(t, 1920, 1080, 960, None, None, (-12, t % 2))
        self.assertEqual(search.deadline, deadline)

    def test_turn_and_backoff_preserve_orbit_budget_but_not_indefinitely(self):
        from core.landing_map import EntranceSearch
        search = EntranceSearch(0.)
        for i in range(80):
            search.step(i/4, 1920, 1080, 500, None, None, (-12, 0))
        self.assertGreater(search.deadline, 50)
        deadline = search.deadline
        for i in range(80, 100):
            search.step(i/4, 1920, 1080, None, None, None, None)
        self.assertEqual(search.deadline, deadline)
        for i in range(100, 380):
            search.step(i/4, 1920, 1080, 500, None, None, (-12, 0))
        self.assertEqual(search.deadline, 96.)

    def test_recovered_map_follows_only_new_verified_house(self):
        route = HouseRoute()
        for i in range(2):
            route.marked(House((500, 500), (300+i*30, 500)), i)
            route.follow(i, 15, True)
            route.follow(i+.7, 15, True)
            route.finish_house(i+.8)
        route.marked(None, 4, map_retry=True)
        self.assertFalse(route.follow(5, 12, True))
        route.marked(House((450, 450), (380, 500)), 7, map_retry=True)
        self.assertTrue(route.follow(8, 72, True))
        self.assertEqual(route.waypoint, (380, 500))
        self.assertEqual(route.remaining, 0)

    def test_failed_map_read_after_second_house_does_not_spend_last_roof(self):
        route = HouseRoute()
        for i in range(2):
            route.marked(House((500, 500), (300+i*30, 500)), i)
            route.follow(i, 15, True)
            route.follow(i+.7, 15, True)
            route.finish_house(i+.8)
        for now in (3, 6):
            route.marked(None, now, map_retry=True)
            self.assertFalse(route.active)
            self.assertEqual(route.remaining, 1)
            self.assertFalse(route.due(now+2))
            self.assertTrue(route.due(now+3))
        route.marked(None, 9, map_retry=True)
        self.assertFalse(route.due(100))
        self.assertEqual(len(route.excluded), 2)

    def test_slow_approach_and_brief_loss_do_not_trigger_backtracking(self):
        route = HouseRoute()
        route.marked(House((500, 500), (500, 500)), 0.)
        for t, distance in enumerate((45, 45, 44, 44, 43, 43, 42, 42, 41, None, 41)):
            route.follow(t, distance, distance is not None)
            self.assertFalse(route.stalled)
        route.follow(17, 41, True)
        self.assertTrue(route.stalled)

    def test_visible_coarse_and_fine_pins_have_no_follow_deadline(self):
        for coarse in (True, False):
            route = HouseRoute(coarse=coarse)
            route.remaining = 1
            route.marked(House((500, 600), (320, 340)), 0.)
            for now, distance in [(0, 180), (55, 132), (85, 102), (180, 80), (200, 80), (300, None)]:
                self.assertTrue(route.follow(now, distance, True))
                self.assertFalse(route.due(now))
                self.assertFalse(route.at_house)
            self.assertTrue(route.follow(301, 18, True))
            self.assertFalse(route.follow(302, 17, True))
            self.assertEqual(route.at_house, not coarse)
            self.assertEqual(route.due(302), coarse)

    def test_overlapping_minimap_pin_can_be_confirmed_by_near_scene_marker(self):
        from core.landing_map import EntranceSearch, near_roof_pin
        frame = np.zeros((1080, 1920, 3), np.uint8)
        yellow = (50, 205, 210)
        cv2.circle(frame, (733, 759), 7, yellow, 2)
        cv2.fillConvexPoly(frame, np.array([(727, 764), (739, 764), (733, 772)]), yellow)
        self.assertTrue(near_roof_pin(frame, 918))
        self.assertFalse(near_roof_pin(frame, 1100))
        search = EntranceSearch(0.)
        self.assertEqual(search.step(6, 1920, 1080, 918, None, None, None), (None, None, False))
        self.assertEqual(search.step(7, 1920, 1080, 918, None, None, None, near_pin=True), (-42, None, True))
        self.assertEqual(search.turn, 0.)
        cv2.circle(frame, (733, 759), 7, yellow, -1)
        self.assertFalse(near_roof_pin(frame, 918))

    def test_corner_without_visual_or_pin_stops_then_resumes_same_side(self):
        from core.landing_map import EntranceSearch
        search = EntranceSearch(0.)
        self.assertEqual(search.step(1, 1920, 1080, 960, None, None, (4, 0)), (0, 's', False))
        self.assertEqual(search.step(2, 1920, 1080, None, None, None, None), (None, None, False))
        self.assertEqual(search.step(3, 1920, 1080, 540, None, None, (0, -11)), (-420, None, False))
        self.assertEqual(search.step(4, 1920, 1080, 960, None, None, (0, -12)), (0, None, True))
        self.assertEqual(search.step(5, 1920, 1080, 960, None, None, (0, -18)), (0, 'w', True))

    def test_backing_against_an_obstacle_switches_to_sideways_view(self):
        from core.landing_map import EntranceSearch
        search = EntranceSearch(0.)
        for t, expected in [(0, (0, 's', False)), (1, (0, 's', False)), (2, (0, None, True))]:
            self.assertEqual(search.step(t, 1920, 1080, 960, None, None, (4, 0)), expected)

    def test_wall_scale_controls_standoff_even_when_roof_is_off_center(self):
        from core.landing_map import EntranceSearch
        search = EntranceSearch(0.)
        wall = dict(x=960, h=800)
        self.assertEqual(search.step(1, 1920, 1080, 960, wall, None, (16, 0)), (0, 's', False))
        wall['h'] = 520
        self.assertEqual(search.step(2, 1920, 1080, 960, wall, None, (18, 0)), (0, None, True))
        self.assertEqual(search.step(3, 1920, 1080, 960, None, None, None), (0, None, True))
        self.assertEqual(search.step(7, 1920, 1080, 960, None, None, None), (None, None, False))

    def test_door_takes_priority_and_keeps_approaching_while_it_grows(self):
        from core.landing_map import EntranceSearch
        search = EntranceSearch(0.)
        search.step(1, 1920, 1080, 960, None, None, (11, 0))
        wall = dict(x=920, h=820)
        door = dict(x=1170, h=150, w=68)
        self.assertEqual(search.step(2, 1920, 1080, 960, wall, door, (10, 0)), (210, None, False))
        for t, h in [(3, 180), (4, 270), (6, 400), (8, 680)]:
            door.update(x=969, h=h)
            self.assertEqual(search.step(t, 1920, 1080, 960, wall, door, (4, 0)), (9, 'w', False))
        # 顶住假门未再接近，也没提示：重新拉开观察距离，不再周期性地扑向同一扇窗。
        self.assertEqual(search.step(11, 1920, 1080, 960, wall, door, (4, 0)), (0, 's', False))
        self.assertEqual(search.step(15, 1920, 1080, 960, None, door, (12, 0)), (0, None, True))
        other = dict(x=650, h=190, w=95)
        self.assertEqual(search.step(16, 1920, 1080, 960, None, other, (12, 0)), (-310, None, False))
        self.assertTrue(search.approaching)

    def test_perimeter_counts_net_turn_not_back_and_forth_or_bad_readings(self):
        from core.landing_map import EntranceSearch
        search = EntranceSearch(0.)
        for offset in [(8, 0), (6, -6), (8, 0), (-8, 0), None, (1, 0), (90, 0)] * 4:
            self.assertFalse(search.lap_complete(offset))
        for offset in [(8, 0), (6, -6), (0, -8), (-6, -6), (-8, 0), (-6, 6), (0, 8), (6, 6)]:
            self.assertFalse(search.lap_complete(offset))
        self.assertTrue(search.lap_complete((8, 0)))

    def test_lost_pin_still_rechecks_with_bounded_retries(self):
        route = HouseRoute((100, 100))
        for index in range(3):
            now = 60 * index
            self.assertTrue(route.due(now))
            route.marked(House((320, 240), (200, 200+index*20)), now)
            self.assertTrue(route.follow(now, 80, True))
            self.assertTrue(route.follow(now+6, None, False))
            self.assertFalse(route.follow(now+7, None, False))
            self.assertFalse(route.follow(now+8, 50, True))
        self.assertFalse(route.due(1000))
        self.assertEqual(len(route.excluded), 4)

    def test_combat_freezes_route_clocks_but_breaks_arrival_confirmation(self):
        route = HouseRoute()
        route.marked(House((500, 600), (320, 340)), 0.)
        self.assertTrue(route.follow(1., 16, True))
        route.exclude_combat_time(60.)
        self.assertTrue(route.follow(61.3, 16, True))
        self.assertFalse(route.follow(62., 16, True))
        self.assertTrue(route.at_house)
        route.exclude_combat_time(12.)
        self.assertEqual(route.entry_until, 94.)
        self.assertEqual(route.remaining, 2)

    def test_fine_pin_requires_stable_aligned_arrival_and_leaves_time_to_enter(self):
        route = HouseRoute()
        route.marked(House((500, 600), (320, 340)), 0)
        self.assertTrue(route.follow(1, 18, True, aligned=False))
        self.assertTrue(route.follow(2, 16, True))
        self.assertTrue(route.follow(2.4, 16, True))
        self.assertFalse(route.follow(2.7, 16, True))
        self.assertTrue(route.at_house)
        self.assertFalse(route.due(8))
        self.assertEqual(route.waypoint, (320, 340))
        route.finish_house(12)
        self.assertFalse(route.at_house)
        self.assertTrue(route.due(12))

    def test_last_coarse_attempt_can_still_trigger_detail_after_sustained_proximity(self):
        route = HouseRoute(coarse=True)
        route.marked(None, 0)
        route.marked(None, 3)
        route.marked(House((120, 110), (120, 110)), 6)
        self.assertTrue(route.follow(7, 45, True))
        self.assertTrue(route.follow(8, 92, True))
        self.assertTrue(route.follow(9, 50, True))
        self.assertFalse(route.follow(10, 48, True))
        self.assertTrue(route.due(10))
        self.assertFalse(route.coarse)
        self.assertEqual(route.remaining, 3)
        self.assertEqual(route.excluded, [])

    def test_radar_alone_and_invalid_matches_never_trigger_zoom(self):
        route = HouseRoute.from_jump((100, 100), 0)
        for now, distance, visible in [(1, 25, False), (2, 25, False), (3, float('nan'), True),
                                       (4, float('nan'), True), (5, -1, True), (6, -1, True)]:
            self.assertTrue(route.follow(now, distance, visible))
            self.assertIsNone(route.near_since)
        self.assertTrue(route.coarse)
        self.assertTrue(route.follow(7, 40, True))
        self.assertTrue(route.follow(8, 41, True))  # 刚落地但距离没缩短
        self.assertIsNone(route.near_since)
        self.assertTrue(route.follow(9, 33, True))
        self.assertFalse(route.follow(10, 32, True))
        self.assertFalse(route.coarse)

    def test_unconfirmed_marker_cannot_be_followed(self):
        route = HouseRoute((100, 100))
        route.marked(None, 5)
        self.assertFalse(route.follow(6, 70, True))
        self.assertFalse(route.due(6))
        self.assertTrue(route.due(8))

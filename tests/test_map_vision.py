"""大地图玩家识别的合成回归，不依赖录像文件。"""
import unittest

import cv2
import numpy as np

from core.map_vision import player_candidates, player_position


YELLOW = (0, 225, 240)


def split_marker():
    # 模拟压缩后断开的标记环和下方圆盘，主体 13×19，左弧与主体相隔两列暗黄。
    frame = np.zeros((80, 100, 3), np.uint8)
    cv2.circle(frame, (33, 29), 7, YELLOW, 2)
    frame[23:26] = 0
    frame[28:32, 38:44] = 0
    y, x = np.ogrid[:80, :100]
    frame[(x - 34.5)**2 + (y - 41.5)**2 <= 9**2] = YELLOW
    frame[41:43, 34:36] = 0
    frame[33:51, 29:31] = (0, 103, 113)
    return frame


def horizontal_split_marker(seam_y=39):
    # 18 像素圆盘，压标后仅剩零碎的上环；两行暗黄断口下方为 18×10 主体。
    frame = np.zeros((80, 100, 3), np.uint8)
    y, x = np.ogrid[:80, :100]
    frame[(x - 34.5)**2 + (y - 41.5)**2 <= 9**2] = YELLOW
    cv2.line(frame, (30, 30), (34, 34), YELLOW, 2)
    frame[23:26, 42] = YELLOW
    frame[seam_y:seam_y+2, 26:44] = (0, 96, 103)
    frame[seam_y, 26] = 0
    frame[41:43, 34:36] = (145, 215, 225)
    return frame


class CenterSplitTests(unittest.TestCase):
    def disk(self, d=18, offset=0, gap=2):
        frame = np.zeros((80, 100, 3), np.uint8)
        y, x = np.ogrid[:d, :d]
        radius = (d-1)/2
        disk = (x-radius)**2 + (y-radius)**2 <= (d//2)**2
        patch = frame[30:30+d, 24:24+d]
        patch[disk] = YELLOW
        start = (d-gap)//2 + offset
        patch[start:start+gap][disk[start:start+gap]] = (0, 96, 103)
        return frame

    def test_split_across_center_has_same_position_as_intact_disk(self):
        for d in (14, 18, 19, 24, 32):
            for gap in (1, 2):
                for offset in (-1, 0, 1):
                    frame = self.disk(d, offset, gap)
                    r = (d-1)/2
                    for vertical in (False, True):
                        with self.subTest(d=d, gap=gap, offset=offset, vertical=vertical):
                            image = cv2.transpose(frame) if vertical else frame
                            center = (24+r, 30+r)
                            self.assertEqual(player_candidates(image), [center[::-1] if vertical else center])

    def test_cross_t_and_diagonal_splits_keep_one_center_even_under_pin(self):
        for d in (14, 18, 19, 24, 32):
            for mode in ('cross', 'cross_with_pin', 't', 'diagonal', 'dark_grid', 'plain_cross'):
                with self.subTest(d=d, mode=mode):
                    frame = self.disk(d, gap=0)
                    patch = frame[30:30+d, 24:24+d]
                    y, x = np.ogrid[:d, :d]
                    r = (d-1)/2
                    if mode == 'diagonal':
                        gap = abs(x-y) <= 1
                    elif mode == 'dark_grid':
                        gap = (y == d//2) | (x == d//2-2) | (x == d//2+2)
                    else:
                        gap = (abs(y-r) <= .6) | ((abs(x-r) <= .6) & ((y >= r) if mode == 't' else True))
                    patch[gap & (patch[:, :, 2] > 0)] = 0 if mode == 'plain_cross' else (0, 96, 103)
                    if mode == 'cross_with_pin':
                        cv2.circle(frame, (24+d//2-2, 30-d//4), d//4+1, YELLOW, 1)
                    self.assertEqual(player_candidates(frame), [(24+r, 30+r)])

    def test_opaque_crosshair_and_off_center_grid_do_not_shift_center(self):
        for d in (14, 18, 19, 24, 32):
            for mode in ('black', 'white', 'off_center', 'compressed'):
                with self.subTest(d=d, mode=mode):
                    frame = self.disk(d, gap=0)
                    patch = frame[30:30+d, 24:24+d]
                    y, x = np.ogrid[:d, :d]
                    r = (d-1)/2
                    if mode in ('black', 'white'):
                        patch[d//2-1:d//2+1] = 0 if mode == 'black' else 245
                    else:
                        gap = (abs(x-r-1) <= 1) | (abs(y-r+1) <= 1)
                        patch[gap & (patch[:, :, 2] > 0)] = (0, 96, 103)
                        if mode == 'compressed':
                            patch[d//2:d//2+2, d//2:d//2+2] = (145, 215, 225)
                    self.assertEqual(player_candidates(frame), [(24+r, 30+r)])
                    self.assertEqual(player_candidates(cv2.transpose(frame)), [(30+r, 24+r)])

    def test_shadow_on_pin_and_extra_seam_cannot_widen_player_disk(self):
        frame = horizontal_split_marker()
        # 压缩后右边缘和下方都有暗黄噪点，白色中心仍可见。
        frame[42:46, 44:46] = (0, 96, 103)
        frame[51:53, 32:37] = (0, 96, 103)
        frame[41:43, 34:36] = 0
        for x in (33, 34, 35):
            with self.subTest(x=x):
                cut = frame.copy()
                band = cut[33:51, x:x+2]
                band[band[:, :, 2] > 135] = (0, 96, 103)
                self.assertEqual(player_candidates(cut), [(34.5, 41.5)])

    def test_one_dim_top_row_and_detached_shadow_do_not_shift_center(self):
        frame = self.disk(gap=0)
        disk = frame[30:48, 24:42]
        disk[:1][disk[:1, :, 2] > 0] = (0, 96, 103)
        disk[:, 7:9][disk[:, 7:9, 2] > 0] = (0, 96, 103)
        frame[49, 29:37] = YELLOW
        self.assertEqual(player_candidates(frame), [(32.5, 38.5)])

    def test_no_center_from_missing_quadrant_wide_gap_or_hollow_pin(self):
        for defect in ('quadrant', 'gap', 'pin'):
            with self.subTest(defect=defect):
                frame = self.disk()
                patch = frame[30:48, 24:42]
                patch[:, 8:10][patch[:, 8:10, 2] != 0] = (0, 96, 103)
                if defect == 'quadrant':
                    patch[:8, :8] = 0
                elif defect == 'gap':
                    patch[6:12] = 0
                else:
                    cv2.circle(frame, (33, 39), 5, (0, 0, 0), -1)
                self.assertEqual(player_candidates(frame), [])

    def test_center_split_is_not_permission_to_join_unrelated_blobs(self):
        for defect in ('square', 'background', 'hollow', 'clipped', 'missing'):
            with self.subTest(defect=defect):
                frame = self.disk()
                if defect == 'square':
                    frame[30:38, 24:42] = frame[40:48, 24:42] = YELLOW
                elif defect == 'background':
                    frame[38:40] = 90
                elif defect == 'hollow':
                    cv2.circle(frame, (33, 39), 4, (0, 0, 0), -1)
                elif defect == 'clipped':
                    frame = frame[31:]
                else:
                    frame[:38] = 0
                self.assertEqual(player_candidates(frame), [])
                self.assertEqual(player_candidates(cv2.transpose(frame)), [])

    def test_disjoint_lookalike_does_not_move_center_between_icons(self):
        frame = self.disk()
        frame[:, 64:82] = self.disk(gap=1)[:, 24:42]
        self.assertCountEqual(player_candidates(frame), [(32.5, 38.5), (72.5, 38.5)])
        self.assertIsNone(player_position(frame))

    def _lower_split_disk(self, fragments=False):
        # 相对 y=13、14 两行暗黄，亮黄部分为 18×13 主体和 12×3 底弧。
        frame = self.disk(offset=5)
        frame[38:40, 32:34] = (145, 215, 225)
        if fragments:
            frame[27:29, 36:40] = YELLOW
            frame[30:33, 42:44] = YELLOW
        return frame

    def test_off_center_seam_keeps_exact_center_in_all_orientations(self):
        for fragments in (False, True):
            frame = self._lower_split_disk(fragments)
            for flip, center in ((None, (32.5, 38.5)), (0, (32.5, 40.5)),
                                 (1, (66.5, 38.5)), (-1, (66.5, 40.5))):
                image = frame if flip is None else cv2.flip(frame, flip)
                for view, expected in ((image, center), (cv2.transpose(image), center[::-1])):
                    with self.subTest(fragments=fragments, expected=expected):
                        self.assertEqual(player_candidates(view), [expected])
                        self.assertEqual(player_position(view), expected)

    def test_lower_split_requires_arc_dark_yellow_seam_and_solid_disk(self):
        for defect in ('missing_arc', 'gray_seam', 'hollow', 'flat_edges'):
            with self.subTest(defect=defect):
                frame = self._lower_split_disk()
                if defect == 'missing_arc':
                    frame[45:48, 24:42] = 0
                elif defect == 'gray_seam':
                    seam = frame[43:45, 24:42]
                    seam[seam[:, :, 2] != 0] = (100, 100, 100)
                elif defect == 'hollow':
                    frame[35:43, 29:37] = 0
                else:
                    frame[30:33, 24:42] = frame[45:48, 24:42] = YELLOW
                self.assertEqual(player_candidates(frame), [])
                self.assertEqual(player_candidates(cv2.transpose(frame)), [])

    def test_lower_split_and_intact_disk_remain_ambiguous(self):
        frame = self._lower_split_disk(fragments=True)
        cv2.circle(frame, (76, 44), 9, YELLOW, -1)
        self.assertCountEqual(player_candidates(frame), [(32.5, 38.5), (76, 44)])
        self.assertIsNone(player_position(frame))


class HorizontalSplitTests(unittest.TestCase):
    def test_locate_disk_not_lower_fragment(self):
        frame = horizontal_split_marker()
        self.assertEqual(player_candidates(frame), [(34.5, 41.5)])
        self.assertEqual(player_position(cv2.flip(frame, 1)), (64.5, 41.5))
        self.assertEqual(player_candidates(frame[34:]), [])

    def test_shallower_split_still_accepts_plain_gap(self):
        frame = horizontal_split_marker(seam_y=37)
        frame[37:39] = 0
        self.assertEqual(player_position(frame), (34.5, 41.5))

    def test_require_both_dark_yellow_rows(self):
        for row in (39, 40):
            with self.subTest(row=row):
                frame = horizontal_split_marker()
                frame[row, 26:44] = (100, 100, 100)
                self.assertEqual(player_candidates(frame), [])

    def test_reject_missing_arc_flat_edges_and_hollow_center(self):
        for defect in ('missing', 'flat_top', 'flat_bottom', 'hollow'):
            with self.subTest(defect=defect):
                frame = horizontal_split_marker()
                if defect == 'missing':
                    frame[:39] = 0
                elif defect == 'flat_top':
                    frame[33:39, 26:44] = YELLOW
                elif defect == 'flat_bottom':
                    frame[47:51, 26:44] = YELLOW
                else:
                    cv2.circle(frame, (35, 42), 4, (0, 0, 0), -1)
                self.assertEqual(player_candidates(frame), [])

    def test_split_and_intact_players_are_ambiguous(self):
        frame = horizontal_split_marker()
        cv2.circle(frame, (76, 44), 9, YELLOW, -1)
        self.assertEqual(len(player_candidates(frame)), 2)
        self.assertIsNone(player_position(frame))


class SplitMarkerTests(unittest.TestCase):
    def test_recover_disk_center_not_pin_or_larger_fragment(self):
        frame = split_marker()
        self.assertEqual(player_candidates(frame), [(34.5, 41.5)])
        self.assertEqual(player_position(cv2.flip(frame, 1)), (64.5, 41.5))

    def test_single_column_seam_and_clipped_marker(self):
        frame = split_marker()
        frame[36:47, 29] = YELLOW
        self.assertEqual(player_position(frame), (34.5, 41.5))
        self.assertEqual(player_candidates(frame[26:]), [])

    def test_second_player_still_makes_position_ambiguous(self):
        frame = split_marker()
        cv2.circle(frame, (76, 44), 9, YELLOW, -1)
        self.assertEqual(len(player_candidates(frame)), 2)
        self.assertIsNone(player_position(frame))

    def test_require_flank_dark_yellow_seam_and_hollow_ring(self):
        for missing in ('flank', 'seam', 'ring', 'cap', 'hole'):
            with self.subTest(missing=missing):
                frame = split_marker()
                if missing == 'flank':
                    frame[33:51, :29] = 0
                elif missing == 'seam':
                    frame[33:51, 29:31] = (105, 105, 105)
                elif missing == 'ring':
                    frame[:32] = 0
                elif missing == 'cap':
                    frame[:26] = 0
                else:
                    frame[26:31, 31:37] = YELLOW
                self.assertEqual(player_candidates(frame), [])

    def test_marker_over_split_rectangle_or_hollow_disk_is_not_a_player(self):
        frame = split_marker()
        frame[33:51, 26:29] = frame[33:51, 31:44] = YELLOW
        self.assertEqual(player_candidates(frame), [])
        frame = split_marker()
        cv2.circle(frame, (35, 42), 5, (0, 0, 0), -1)
        self.assertEqual(player_candidates(frame), [])

    def test_pin_alone_and_pin_beside_player(self):
        frame = np.zeros((80, 100, 3), np.uint8)
        cv2.circle(frame, (34, 30), 7, YELLOW, 2)
        cv2.fillConvexPoly(frame, np.array([(29, 36), (39, 36), (34, 43)]), YELLOW)
        self.assertEqual(player_candidates(frame), [])
        cv2.circle(frame, (76, 44), 9, YELLOW, -1)
        self.assertEqual(player_position(frame), (76, 44))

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

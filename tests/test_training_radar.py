import math
import unittest
from pathlib import Path

import cv2
import numpy as np

from core.training_radar import is_yellow_pin, pin_at_roof, training_radar_distance, training_radar_offset


YELLOW = (0, 230, 230)


def draw_pin(frame, x, y, color=YELLOW):
    cv2.circle(frame, (x, y-3), 7, color, -1)
    cv2.fillConvexPoly(frame, np.array([(x-6, y), (x+6, y), (x, y+10)]), color)
    cv2.circle(frame, (x, y-3), 3, (55, 55, 55), -1)


class TrainingRadarTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((1080, 1920, 3), np.uint8)
        path = Path(__file__).resolve().parents[1] / 'image' / 'target2.png'
        self.templates = [{'name': path.name, 'template': cv2.imread(str(path)), 'mask': None}]

    def distance(self):
        return training_radar_distance(self.frame, self.templates)

    def test_measures_from_detected_disk_not_search_box_center(self):
        for player, pin in [((1758, 921), (1647, 878)), ((1690, 846), (1762, 900))]:
            with self.subTest(player=player, pin=pin):
                self.frame.fill(0)
                cv2.circle(self.frame, player, 9, YELLOW, -1)
                cv2.circle(self.frame, player, 1, (0, 0, 0), -1)
                draw_pin(self.frame, *pin)
                self.assertAlmostEqual(self.distance(), math.dist(player, pin), delta=1)

    def test_cross_split_player_still_measures_to_separate_pin(self):
        cv2.circle(self.frame, (1760, 920), 9, YELLOW, -1)
        disk = self.frame[911:930, 1751:1770]
        y, x = np.ogrid[:19, :19]
        disk[((x == 9) | (y == 9) | (x == 8) | (y == 8)) & (disk[:, :, 2] > 0)] = (0, 96, 103)
        draw_pin(self.frame, 1700, 840)
        self.assertEqual(self.distance(), 100)

    def test_roof_bearing_uses_tip_not_center_and_requires_unique_marker(self):
        cv2.circle(self.frame, (1760, 920), 9, YELLOW, -1)
        draw_pin(self.frame, 1742, 910)
        self.assertEqual(training_radar_offset(self.frame, self.templates, roof=True), (-18, 0))
        draw_pin(self.frame, 1680, 832)
        self.assertIsNone(training_radar_offset(self.frame, self.templates, roof=True))

    def test_offset_team_number_does_not_shift_player_or_count_as_pin(self):
        cv2.circle(self.frame, (1755, 908), 6, YELLOW, 2)
        cv2.circle(self.frame, (1760, 920), 8, YELLOW, -1)
        self.assertIsNone(self.distance())
        draw_pin(self.frame, 1700, 840)
        self.assertAlmostEqual(self.distance(), 100, delta=1)

    def test_near_arrival_threshold_and_merged_icons(self):
        for distance in (18, 19, 20):
            with self.subTest(distance=distance):
                self.frame.fill(0)
                cv2.circle(self.frame, (1780, 940), 9, YELLOW, -1)
                draw_pin(self.frame, 1780 + distance, 940)
                self.assertEqual(self.distance(), float(distance))

        self.frame.fill(0)
        cv2.circle(self.frame, (1780, 940), 9, YELLOW, -1)
        draw_pin(self.frame, 1780, 922)  # 同样相距 18 px，但尖尾与玩家连成一块。
        self.assertIsNone(self.distance())

    def test_missing_or_ambiguous_evidence_returns_none(self):
        self.assertIsNone(training_radar_distance(None, self.templates))
        self.assertIsNone(self.distance())
        draw_pin(self.frame, 1700, 850)
        self.assertIsNone(self.distance())
        cv2.circle(self.frame, (1760, 920), 9, YELLOW, -1)
        cv2.circle(self.frame, (1800, 890), 9, YELLOW, -1)
        self.assertIsNone(self.distance())
        cv2.circle(self.frame, (1800, 890), 9, (0, 0, 0), -1)
        draw_pin(self.frame, 1830, 930)
        self.assertIsNone(self.distance())

    def test_rejects_distractors_and_pins_outside_minimap(self):
        cv2.circle(self.frame, (1760, 920), 9, YELLOW, -1)
        draw_pin(self.frame, 1510, 850)
        draw_pin(self.frame, 1720, 880, (230, 230, 0))
        cv2.rectangle(self.frame, (1660, 900), (1674, 920), YELLOW, -1)
        cv2.ellipse(self.frame, (1800, 960), (7, 10), 0, 0, 360, YELLOW, 2)
        self.assertIsNone(self.distance())
        draw_pin(self.frame, 1700, 840)
        self.assertAlmostEqual(self.distance(), 100, delta=1)

    def test_solid_pin_and_hollow_player_are_not_interchangeable(self):
        draw_pin(self.frame, 1700, 840)
        cv2.circle(self.frame, (1760, 920), 9, YELLOW, -1)
        cv2.circle(self.frame, (1760, 920), 3, (0, 0, 0), -1)
        self.assertIsNone(self.distance())

        pin = self.frame[830:851, 1693:1708, 1] > 150
        self.assertTrue(is_yellow_pin(pin, self.templates))
        pin[4:11, 4:11] = True
        self.assertFalse(is_yellow_pin(pin, self.templates))

    def test_zoomed_pin_tip_tolerance_is_bounded_and_does_not_relax_overview(self):
        draw_pin(self.frame, 700, 720)
        # 图钉尖端在 (700, 730)，8 倍图的配准误差可略大于全图。
        self.assertFalse(pin_at_roof(self.frame, (700, 735), self.templates))
        self.assertTrue(pin_at_roof(self.frame, (700, 735), self.templates, scale=8))
        self.assertFalse(pin_at_roof(self.frame, (700, 737), self.templates, scale=8))

    def test_requires_visible_template_shape(self):
        cv2.circle(self.frame, (1760, 920), 9, YELLOW, -1)
        draw_pin(self.frame, 1700, 840)
        self.assertIsNone(training_radar_distance(self.frame, []))
        template = self.templates[0]['template']
        mask = np.zeros(template.shape[:2], np.uint8)
        self.templates[0]['mask'] = mask
        self.assertIsNone(self.distance())
        mask.fill(255)
        self.assertAlmostEqual(self.distance(), 100, delta=1)

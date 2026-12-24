"""合成画面与仓库已有地图样本回归，不截取游戏或发送键鼠。"""
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from core.flight import FlightSegment, detect_flight_segment
from core.mixins import MathMixin


class FlightTests(unittest.TestCase):
    def test_distance_uses_endpoints_not_infinite_extension(self):
        line = FlightSegment((100, 200), (600, 200))
        self.assertEqual(line.distance(140, 155), 45)
        self.assertEqual(line.distance(640, 230), 50)
        self.assertEqual(line.distance(40, 200), 60)
        self.assertEqual(FlightSegment((1, 2), (1, 2)).distance(4, 6), 5)

    def test_local_map_samples(self):
        images = Path(__file__).resolve().parents[1]/'image'
        for name, expected in [('debug_gamemap', [(100, 370), (829, 828)]),
                               ('diagnosis_result', [(399, 110), (438, 928)]),
                               ('map', []), ('map2', []), ('check_ref_points', []), ('detected_points', [])]:
            with self.subTest(name=name):
                data = np.fromfile(images/f'{name}.png', np.uint8)
                line = detect_flight_segment(cv2.imdecode(data, cv2.IMREAD_COLOR))
                if not expected:
                    self.assertIsNone(line)
                    continue
                self.assertIsNotNone(line)
                for point in expected:
                    self.assertLess(line.distance(*point), 5)

    def test_dashed_lines_with_gap_and_unrelated_red_markers(self):
        for width, angle in ((width, angle) for width in (1, 2) for angle in range(180)):
            with self.subTest(width=width, angle=angle):
                frame = np.zeros((1080, 1080, 3), np.uint8)
                d = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
                for i in range(-400, 400, 32):
                    if abs(i) > 41:
                        a, b = (np.rint(540 + t*d).astype(int) for t in (i, i + 15))
                        cv2.line(frame, a, b, (0, 0, 255), width)
                for pt in np.random.default_rng(3).integers(0, 1080, (15, 2)):
                    cv2.circle(frame, pt, 7, (0, 0, 255), -1)
                line = detect_flight_segment(frame)
                self.assertIsNotNone(line)
                self.assertLess(line.distance(540, 540), 2)

    def test_red_hue_wraparound_and_non_red_lines(self):
        for hue in (0, 7, 171, 179, 30, 60, 120):
            with self.subTest(hue=hue):
                hsv = np.zeros((640, 640, 3), np.uint8)
                cv2.line(hsv, (40, 300), (600, 300), (hue, 255, 255), 2)
                line = detect_flight_segment(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
                self.assertEqual(line is not None, hue <= 8 or hue >= 170)

    def test_no_line_from_blobs_short_segment_or_wide_strip(self):
        frame = np.zeros((1080, 1080, 3), np.uint8)
        red = (0, 0, 255)
        for point in [(50, 60), (920, 720), (250, 760)]:
            cv2.circle(frame, point, 14, red, -1)
        self.assertIsNone(detect_flight_segment(frame))
        cv2.line(frame, (200, 200), (400, 200), red, 2)
        self.assertIsNone(detect_flight_segment(frame))
        frame.fill(0)
        cv2.rectangle(frame, (120, 100), (950, 140), red, -1)
        self.assertIsNone(detect_flight_segment(frame))

    @patch('builtins.print')
    def test_priority_only_inside_jump_limit_and_empty_input_is_safe(self, _):
        bot = MathMixin()
        bot.ref_width = bot.ref_height = bot.MAP_SIZE = 1080
        bot.jump_distance_threshold = 150
        bot.target_points = [dict(name='A', x=400, y=250, priority=1),
                             dict(name='B', x=550, y=270, priority=4),
                             dict(name='C', x=750, y=200, priority=9)]
        line = FlightSegment((100, 200), (600, 200))
        self.assertEqual(bot.find_best_target(line)[0]['name'], 'B')
        self.assertEqual(bot.find_best_target(FlightSegment((100, 10), (600, 10)))[0]['name'], 'A')
        self.assertIsNone(bot.find_best_target(None)[0])
        bot.target_points = []
        self.assertIsNone(bot.find_best_target(line)[0])

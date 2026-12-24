# -*- coding: utf-8 -*-
"""跑毒/安全区进入策略回归：合成大地图验证白圈、玩家点与进圈终点计算。"""
import math
import unittest
from pathlib import Path

import cv2
import numpy as np

from core.circle import (Circle, CircleDecision, MAP_ROI, decide, entry_target_point,
                         find_player_centroid, find_safe_zone_circle, nearest_candidate)
from core.strategy import StrategySettings


def map_frame(center=(964, 540), radius=300, player=None):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    if radius > 0:
        cv2.circle(frame, center, radius, (235, 235, 235), 3)
    if player is not None:
        cv2.circle(frame, player, 7, (0, 230, 230), -1)   # BGR 黄
    return frame


class SafeZoneDetectionTests(unittest.TestCase):
    def test_detects_white_circle_in_map_roi(self):
        circle = find_safe_zone_circle(map_frame())
        self.assertIsNotNone(circle)
        self.assertAlmostEqual(circle.cx, 964, delta=6)
        self.assertAlmostEqual(circle.cy, 540, delta=6)
        self.assertAlmostEqual(circle.r, 300, delta=8)

    def test_blank_or_invalid_frame_returns_none(self):
        self.assertIsNone(find_safe_zone_circle(None))
        self.assertIsNone(find_safe_zone_circle(np.zeros((1080, 1920, 3), np.uint8)))
        self.assertIsNone(find_safe_zone_circle(np.zeros((10, 10, 3), np.uint8)))

    def test_player_centroid_found_inside_map_roi(self):
        point = find_player_centroid(map_frame(player=(1180, 660)))
        self.assertIsNotNone(point)
        self.assertAlmostEqual(point[0], 1180, delta=3)
        self.assertAlmostEqual(point[1], 660, delta=3)
        self.assertIsNone(find_player_centroid(map_frame()))

    def test_large_hollow_marker_is_not_player_and_multiple_players_are_ambiguous(self):
        frame = map_frame(player=(1180, 660))
        cv2.circle(frame, (940, 540), 15, (0, 230, 230), 3)
        self.assertEqual(find_player_centroid(frame), (1180, 660))
        cv2.circle(frame, (1100, 520), 7, (0, 230, 230), -1)
        self.assertIsNone(find_player_centroid(frame))

    def test_map_roi_is_original(self):
        self.assertEqual(MAP_ROI, (424, 0, 1080, 1080))


class EntryDecisionTests(unittest.TestCase):
    def setUp(self):
        self.circle = Circle(964, 540, 300)

    def test_inside_waits(self):
        d = decide(self.circle, (964, 540), entry_mode='持续进圈')
        self.assertEqual(d.action, 'wait')
        d = decide(self.circle, (964 + 300, 540), entry_mode='持续进圈')
        self.assertEqual(d.action, 'wait')

    def test_uses_strategy_defaults(self):
        s = StrategySettings()
        d = decide(self.circle, (1400, 900), entry_mode=s.circle_entry_mode,
                   target_mode=s.circle_target_mode, phase=4, outside_count=2)
        self.assertEqual(d.action, 'run')
        self.assertIsNotNone(d.target)

    def test_die_mode_never_runs(self):
        d = decide(self.circle, (1400, 900), entry_mode='原地等死', outside_count=5)
        self.assertEqual(d.action, 'die')
        self.assertIsNone(d.target)

    def test_outside_needs_confirmation(self):
        self.assertEqual(decide(self.circle, (1400, 900), entry_mode='持续进圈',
                                outside_count=1).action, 'wait')
        self.assertEqual(decide(self.circle, (1400, 900), entry_mode='持续进圈',
                                outside_count=2).action, 'run')

    def test_reverse_mode_only_on_its_phase(self):
        d = decide(self.circle, (1400, 900), entry_mode='四阶段反跑', phase=2, outside_count=2)
        self.assertEqual(d.action, 'wait')
        self.assertIn('反跑阶段', d.reason)
        d = decide(self.circle, (1400, 900), entry_mode='四阶段反跑', phase=4, outside_count=2)
        self.assertEqual(d.action, 'run')

    def test_unknown_mode_waits(self):
        self.assertEqual(decide(self.circle, (1400, 900), entry_mode='乱填', outside_count=2).action, 'wait')

    def test_target_for_edge_mode_lies_on_circle_edge_toward_player(self):
        d = decide(self.circle, (1400, 900), entry_mode='持续进圈', target_mode='毒圈边', outside_count=2)
        tx, ty = d.target
        dist = math.hypot(tx - self.circle.cx, ty - self.circle.cy)
        self.assertAlmostEqual(dist, self.circle.r * 0.85, delta=1.0)
        # 目标方向与玩家同向
        self.assertAlmostEqual((tx - self.circle.cx) / dist, (1400 - self.circle.cx) / math.hypot(1400 - 964, 900 - 540), delta=0.01)

    def test_center_mode_generates_multiple_candidates(self):
        candidates = entry_target_point(self.circle, '持续进圈', '毒圈中点')
        self.assertEqual(len(candidates), 3 * 12)
        d = decide(self.circle, (1400, 900), entry_mode='持续进圈', target_mode='毒圈中点', outside_count=2)
        self.assertEqual(d.action, 'run')
        self.assertLess(math.hypot(d.target[0] - self.circle.cx, d.target[1] - self.circle.cy),
                        self.circle.r)

    def test_nearest_candidate_picks_closest(self):
        c1 = ('point', 2000, 100)
        c2 = ('point', 900, 900)
        self.assertEqual(nearest_candidate([c1, c2], (880, 920)), c2)
        self.assertIsNone(nearest_candidate([], (0, 0)))


class PhaseTemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from core.circle import load_phase_templates
        cls.templates = load_phase_templates(Path(__file__).resolve().parent.parent / 'image')

    def make_frame(self, phase, x=1830, y=750):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        mask = self.templates[phase][1]
        frame[y:y + mask.shape[0], x:x + mask.shape[1]][mask > 0] = (235, 235, 235)
        return frame

    def test_templates_loaded_for_all_six_phases(self):
        from core.circle import PHASE_ROI
        self.assertEqual(sorted(self.templates), [1, 2, 3, 4, 5, 6])
        self.assertEqual(PHASE_ROI, (1810, 740, 1905, 790))
        self.assertEqual(self.templates[1][0].shape[:2], (21, 49))

    def test_each_phase_is_recognized(self):
        from core.circle import phase_from_template
        for phase in range(1, 7):
            self.assertEqual(phase_from_template(self.make_frame(phase), templates=self.templates), phase)

    def test_shifted_and_noisy_phase_still_recognized(self):
        from core.circle import phase_from_template
        frame = self.make_frame(3, x=1827, y=749).astype(np.int16)
        noisy = np.clip(frame + np.random.default_rng(2).integers(-15, 15, frame.shape), 0, 255).astype(np.uint8)
        self.assertEqual(phase_from_template(noisy, templates=self.templates), 3)

    def test_blank_or_filled_roi_is_none(self):
        from core.circle import phase_from_template
        self.assertIsNone(phase_from_template(np.zeros((1080, 1920, 3), np.uint8), templates=self.templates))
        self.assertIsNone(phase_from_template(np.full((1080, 1920, 3), 230, np.uint8), templates=self.templates))
        self.assertIsNone(phase_from_template(None, templates=self.templates))
        self.assertIsNone(phase_from_template(self.make_frame(4), templates={}))


if __name__ == '__main__':
    unittest.main()

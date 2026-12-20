"""真人化输入的离线回归测试：不触发任何真实输入。"""
import math
import random
import unittest
from unittest.mock import patch

from core import humanize
from core.camera import camera_steps


class HumanizeTimingTests(unittest.TestCase):
    def test_delay_bounds_and_variance(self):
        values = [humanize.lognormal_delay(1.0, 0.25, 0.5, 1.5) for _ in range(200)]
        self.assertTrue(all(0.5 <= v <= 1.5 for v in values))
        self.assertGreater(max(values) - min(values), 0.2)

    def test_hold_bounds(self):
        for _ in range(200):
            self.assertTrue(0.035 <= humanize.hold_time() <= 0.18)
            self.assertTrue(0.045 <= humanize.click_hold() <= 0.14)
            self.assertTrue(0.14 <= humanize.react_time() <= 0.36)

    def test_jitter_point_is_near_center(self):
        xs = [humanize.jitter_point(500, 300)[0] for _ in range(200)]
        self.assertLess(abs(sum(xs) / len(xs) - 500), 10)
        self.assertGreater(len(set(xs)), 5)


class CursorPathTests(unittest.TestCase):
    def test_endpoint_and_monotone_time(self):
        rng = random.Random(7)
        for x0, y0, x1, y1 in [(0, 0, 500, 300), (500, 300, 0, 0), (10, 10, 10, 400),
                              (100, 100, 104, 101), (640, 360, 900, 380)]:
            path = humanize.cursor_path(x0, y0, x1, y1, rng=rng)
            self.assertTrue(path)
            self.assertTrue(all(a[0] < b[0] for a, b in zip(path, path[1:])))
            self.assertEqual(path[-1][1:], (x1, y1))
            self.assertLessEqual(path[0][0], 0.05)

    def test_long_move_overshoots_and_returns(self):
        rng = random.Random(3)
        path = humanize.cursor_path(0, 0, 400, 0, rng=rng)
        xs = [p[1] for p in path]
        self.assertGreater(max(xs), 400)       # 过冲
        self.assertEqual(xs[-1], 400)          # 回正
        self.assertTrue(all(abs(y) < 60 for _, _, y in path))  # 弧线不至于离谱

    def test_short_move_has_no_overshoot(self):
        path = humanize.cursor_path(10, 10, 14, 10, rng=random.Random(1))
        self.assertEqual(max(p[1] for p in path), 14)

    def test_play_cursor_path_respects_cancel(self):
        path = humanize.cursor_path(0, 0, 300, 0, rng=random.Random(2))
        calls = []
        with patch('core.humanize.time.sleep'):
            self.assertFalse(humanize.play_cursor_path(path, lambda x, y: calls.append((x, y)),
                                                       cancelled=lambda: len(calls) >= 2))
        self.assertEqual(len(calls), 2)


class HumanCameraTests(unittest.TestCase):
    def test_human_camera_keeps_endpoint_inside_bounds(self):
        rng = random.Random(11)
        for dx, dy in [(300, 0), (-120, 0), (0, 500), (40, 52), (5, 0)]:
            steps = list(camera_steps(dx, dy, step_ms=6, scale=1, sway=4, human=True, rng=rng))
            self.assertEqual((sum(x for _, x, _ in steps), sum(y for _, _, y in steps)), (dx, dy))
            self.assertTrue(all(a[0] < b[0] for a, b in zip(steps, steps[1:])))
            self.assertTrue(all(x * dx >= 0 for _, x, _ in steps))

    def test_human_camera_duration_varies(self):
        rng = random.Random(5)
        ends = [list(camera_steps(300, 0, step_ms=6, scale=1, sway=4, human=True, rng=rng))[-1][0]
                for _ in range(30)]
        self.assertGreater(max(ends) - min(ends), 0.02)
        # 300 计数的基础时长约 0.081s，±3σ 的对数正态浮动后仍应有界
        self.assertTrue(all(0.045 < e < 0.13 for e in ends))

    def test_default_behaviour_unchanged(self):
        steps = list(camera_steps(300, 0, step_ms=6, scale=1, sway=4))
        self.assertEqual(sum(x for _, x, _ in steps), 300)
        self.assertEqual(list(camera_steps(0, 0, step_ms=6, scale=1, sway=4)), [])


if __name__ == '__main__':
    unittest.main()

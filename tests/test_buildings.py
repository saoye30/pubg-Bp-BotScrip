"""只用合成场景和仓库外墙参考图，不读取玩家录像或游戏窗口。"""
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from core import buildings


def room(horizon=138):
    gray = np.full((270, 480), 78, np.uint8)
    gray[horizon:] = 106
    for x in range(25, 440, 60):
        cv2.rectangle(gray, (x, 46), (x+42, horizon-5), 43, 3)
        cv2.line(gray, (x, 78), (x+42, 78), 125, 2)
    for x in range(-240, 760, 54):
        start = 220 + (x-220)//3
        cv2.line(gray, (start, horizon), (x, 270), 64, 2)
    for y in range(horizon+10, 270, 12):
        cv2.line(gray, (0, y), (479, y), 83, 1)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


class IndoorsTests(unittest.TestCase):
    def test_different_floor_angles_and_scales(self):
        for horizon, scale in ((105, 1), (138, 2), (168, 3)):
            with self.subTest(horizon=horizon):
                frame = cv2.resize(room(horizon), None, fx=scale, fy=scale)
                self.assertTrue(buildings.indoors(frame))

    def test_panel_with_uprights_and_crossbars_has_no_depth(self):
        panel = np.full((270, 480, 3), 72, np.uint8)
        for x in range(24, 480, 46):
            cv2.line(panel, (x, 0), (x, 269), (37, 42, 55), 3)
        for y in (70, 155, 225):
            cv2.rectangle(panel, (0, y), (479, y+14), (99, 116, 122), -1)
        self.assertFalse(buildings.indoors(panel))

    def test_visible_room_beyond_full_height_jamb_is_not_entry(self):
        for edge in (65, 128):
            scene = room()
            scene[:, :edge] = 130
            scene[:, 285:] = 45
            cv2.line(scene, (edge, 0), (edge+9, 269), (22, 22, 22), 6)
            self.assertFalse(buildings.indoors(scene))

    def test_sky_blurred_inventory_and_map(self):
        outside = room()
        outside[:85, :180] = 210
        self.assertFalse(buildings.indoors(outside))
        inventory = cv2.GaussianBlur(room(), (19, 19), 5)
        for x in (25, 85, 225, 295):
            cv2.rectangle(inventory, (x, 60), (x+38, 200), (44, 44, 44), 1)
        self.assertFalse(buildings.indoors(inventory))
        terrain = np.random.default_rng(42).integers(20, 106, (270, 480, 3), dtype=np.uint8)
        for x in range(0, 480, 40):
            cv2.line(terrain, (x, 0), (x, 269), (140, 140, 140), 1)
        cv2.line(terrain, (0, 45), (360, 225), (200, 200, 200), 4)
        self.assertFalse(buildings.indoors(terrain))


class FacadeTests(unittest.TestCase):
    def setUp(self):
        self.ref = next(ref for ref in buildings._references() if ref[0] == 'cabin')
        self.frame = np.full((540, 960, 3), 90, np.uint8)
        self.frame[150:255, 280:600] = self.ref[2][:, :, None]

    def test_only_verified_door_patch_can_yield_an_opening(self):
        wall, opening = buildings.facade(self.frame)
        self.assertEqual(wall['facade'], 'cabin')
        self.assertAlmostEqual(opening['x'], 390, delta=3)
        self.frame[180:255, 365:414] = 80
        wall, opening = buildings.facade(self.frame)
        self.assertEqual(wall['facade'], 'cabin')
        self.assertIsNone(opening)

    def test_sparse_correspondences_need_wall_confirmation_and_never_give_door(self):
        # 固定六个匹配点，避免用某一版本 SIFT 的关键点数量作为测试前提。
        keys = np.float32([(24, 33), (35, 60), (80, 52), (136, 68), (216, 36), (290, 44)])
        features = np.eye(12, dtype=np.float32)
        ref = (*self.ref[:3], keys, features[:len(keys)])
        points = np.vstack([keys + np.float32([280, 150]), keys])
        with patch.object(buildings, '_references', return_value=[ref]), \
                patch.object(buildings, '_features', return_value=(points, features)):
            wall, opening = buildings.facade(self.frame)
            self.assertAlmostEqual(wall['x'], 440, delta=1)
            self.assertIsNone(opening)
            self.assertIsNone(buildings.facade(cv2.resize(room(), (960, 540))))

    def test_no_facade_in_flat_or_interior_scene(self):
        self.assertIsNone(buildings.facade(np.zeros_like(self.frame)))
        self.assertIsNone(buildings.facade(room()))


class FacadeWorkerTests(unittest.TestCase):
    def setUp(self):
        self.frame = room()
        self.result = (dict(x=160, y=130, h=140, w=240), None)

    def test_one_snapshot_no_queue_or_duplicate_and_no_wait(self):
        gate = threading.Event()
        calls = []
        def detect(frame):
            gate.wait(2)
            calls.append(frame.copy())
            return self.result
        worker = buildings.FacadeWorker(detect)
        self.addCleanup(worker.close)
        self.addCleanup(gate.set)
        first = self.frame.copy()
        self.assertIsNone(worker.update(first, 0., 0., 'a'))
        first[:] = 0
        task = worker.pending
        self.assertIsNone(worker.update(self.frame, .32, .32, 'a'))
        self.assertIs(worker.pending, task)
        self.assertFalse(task.done())
        gate.set()
        task.result(timeout=2)
        self.assertTrue(np.array_equal(calls[0], self.frame))
        self.assertIs(worker.update(self.frame, .33, .33, 'a'), self.result)
        worker.pending.result(timeout=2)
        self.assertIs(worker.update(self.frame, .38, .38, 'a'), self.result)
        self.assertIsNone(worker.update(self.frame, .40, .40, 'a'))
        self.assertEqual(len(calls), 2)

    def test_stale_changed_invalidated_or_other_house_cannot_steer(self):
        for reason in ('old', 'scene', 'pause', 'house'):
            with self.subTest(reason=reason):
                worker = buildings.FacadeWorker(lambda frame: self.result)
                self.addCleanup(worker.close)
                worker.update(self.frame, 0., 0., 'a')
                if reason == 'pause':
                    worker.invalidate()
                worker.pending.result(timeout=2)
                frame = np.zeros_like(self.frame) if reason == 'scene' else self.frame
                now = .8 if reason == 'old' else .25
                self.assertIsNone(worker.update(frame, .2, now, 'b' if reason == 'house' else 'a'))

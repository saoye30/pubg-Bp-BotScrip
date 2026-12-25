# -*- coding: utf-8 -*-
"""打伤害模块回归：模型输出解析、NMS、选靶与瞄准几何，不启动游戏。"""
import threading
from unittest.mock import Mock, patch
import unittest
from pathlib import Path

import numpy as np

from core.damage_mode import (BODY_AIM_OFFSET, CLASS_BODY, CLASS_HEAD, CONF_THRESHOLD, Detection,
                              DamageRunner,
                              OnnxHeadBodyDetector, aim_point, dedupe, parse_yolo_output, select_target)

MODEL = Path(__file__).resolve().parent.parent / 'models' / 'v26.onnx'


def det(cls, x1, y1, x2, y2, conf=0.9):
    return Detection(x1, y1, x2, y2, conf, cls)


class ParseTests(unittest.TestCase):
    def test_parse_scales_320_to_1920x1080_and_thresholds(self):
        out = np.array([[[10, 20, 42, 52, 0.9, 0], [0, 0, 5, 5, 0.2, 1], [12, 20, 40, 60, 0.8, 1]]], np.float32)
        d = parse_yolo_output(out)
        # x 按 1920/320=6 倍、y 按 1080/320=3.375 倍缩放；低置信度 0.2 被过滤
        self.assertEqual(len(d), 2)
        self.assertEqual((d[0].x1, d[0].y1, d[0].x2, d[0].y2), (60, 67.5, 252, 175.5))
        self.assertEqual({x.cls for x in d}, {CLASS_HEAD, CLASS_BODY})

    def test_parse_flat_output_and_empty(self):
        flat = np.array([[10, 10, 40, 40, 0.9, 1]], np.float32)
        self.assertEqual(len(parse_yolo_output(flat)), 1)
        self.assertEqual(parse_yolo_output(np.zeros((0, 6), np.float32)), [])
        self.assertEqual(parse_yolo_output(None), [])

    def test_dedupe_keeps_higher_confidence_same_class(self):
        a = det(CLASS_HEAD, 100, 100, 140, 140, 0.9)
        b = det(CLASS_HEAD, 102, 102, 142, 142, 0.7)
        c = det(CLASS_BODY, 100, 100, 160, 300, 0.8)
        kept = dedupe([a, b, c], 0.6)
        self.assertEqual(kept, [a, c])

    def test_aim_point_head_center_body_below_center(self):
        h = det(CLASS_HEAD, 100, 100, 140, 140)
        b = det(CLASS_BODY, 100, 100, 160, 300)
        self.assertEqual(aim_point(h), (120, 120))
        ax, ay = aim_point(b)
        self.assertEqual(ax, 130)
        self.assertEqual(ay, 100 + BODY_AIM_OFFSET * 200)

    def test_threshold_is_0_6(self):
        self.assertEqual(CONF_THRESHOLD, 0.6)
        out = np.array([[[10, 10, 40, 40, 0.59, 1], [10, 10, 40, 40, 0.6, 1],
                         [50, 50, 80, 80, 0.61, 1]]], np.float32)
        self.assertEqual(len(parse_yolo_output(out)), 2)


class SelectTests(unittest.TestCase):
    def test_nearer_person_overrides_previous_distant_head(self):
        far_head = det(CLASS_HEAD, 947, 505, 973, 531)
        far = det(CLASS_BODY, 930, 520, 990, 616)
        near = det(CLASS_BODY, 95, 610, 215, 910)
        near_head = det(CLASS_HEAD, 135, 585, 189, 639)
        self.assertEqual(select_target([far, far_head, near], previous=far_head), near)
        self.assertEqual(select_target([near, far, far_head, near_head], previous=far_head), near_head)
        self.assertEqual(select_target([far, near], previous=far), near)
        self.assertEqual(select_target([far_head, near_head], previous=far_head), near_head)

    def test_head_preferred_over_body(self):
        head = det(CLASS_HEAD, 930, 500, 990, 560)
        body = det(CLASS_BODY, 900, 560, 1020, 800)
        chosen = select_target([body, head], (960, 540), 1920, 1080, head_frames=2)
        self.assertEqual(chosen.cls, CLASS_HEAD)

    def test_body_used_when_no_head(self):
        body = det(CLASS_BODY, 900, 400, 1020, 700)
        chosen = select_target([body], (960, 540), head_frames=0)
        self.assertEqual(chosen.cls, CLASS_BODY)

    def test_none_when_empty(self):
        self.assertIsNone(select_target([], (960, 540)))

    def test_previous_target_tracking_prefers_same_object(self):
        prev = det(CLASS_BODY, 400, 300, 520, 700, 0.7)
        other = det(CLASS_BODY, 900, 400, 1020, 700, 0.95)
        moved = det(CLASS_BODY, 430, 300, 550, 700, 0.8)
        chosen = select_target([other, moved], (960, 540), previous=prev)
        self.assertEqual(chosen, moved)

    def test_previous_target_lost_falls_back(self):
        prev = det(CLASS_HEAD, 100, 100, 120, 130, 0.9)
        body = det(CLASS_BODY, 900, 400, 1020, 700, 0.9)
        chosen = select_target([body], (960, 540), previous=prev)
        self.assertEqual(chosen.cls, CLASS_BODY)


@unittest.skipUnless(MODEL.is_file(), 'v26.onnx not bundled')
class DamageRunnerTests(unittest.TestCase):
    def setUp(self):
        self.bot = Mock(is_paused=False, _pause_generation=0, _input_lock=threading.RLock())
        self.bot.strategy.damage_mode = '是'
        self.bot.check_interrupt.return_value = False
        self.bot._ground_input_allowed.return_value = True
        self.detector = Mock()
        self.detector.detect.return_value = [det(CLASS_HEAD, 40, 40, 60, 60)]
        self.runner = DamageRunner(self.bot, self.detector)
        self.frame = np.zeros((100, 100, 3), np.uint8)
        self.clock = self.enterContext(patch('core.damage_mode.time.monotonic', return_value=10.1))
        self.cursor = self.enterContext(patch('logic.solo.cursor_visible', return_value=False))

    def test_inference_cannot_reuse_frame_after_pause_and_resume(self):
        def detect(frame):
            self.bot._pause_generation += 1
            return [det(CLASS_HEAD, 40, 40, 60, 60)]
        self.detector.detect.side_effect = detect
        self.assertFalse(self.runner.tick(10., self.frame))
        self.assertTrue(self.runner.discard_frame)
        self.bot.human_click.assert_not_called()

    def test_expired_frame_leaves_cooldown_for_navigation(self):
        self.clock.return_value = 11.
        self.assertFalse(self.runner.tick(10., self.frame))
        self.assertTrue(self.runner.discard_frame)
        self.assertFalse(self.runner.tick(11.1, self.frame))
        self.assertFalse(self.runner.discard_frame)
        self.detector.detect.assert_called_once()
        self.bot.human_click.assert_not_called()

    def test_cursor_opened_during_detection_cancels_action(self):
        self.cursor.side_effect = [False, True]
        self.assertFalse(self.runner.tick(10., self.frame))
        self.bot.human_click.assert_not_called()
        self.bot.rotate_mouse_raw.assert_not_called()

    def test_current_frame_can_act_but_cancelled_click_does_not_count(self):
        self.assertTrue(self.runner.tick(10., self.frame))
        self.bot.human_click.assert_called_once_with(move=False)
        self.clock.return_value = 11.
        self.bot.human_click.return_value = False
        self.assertFalse(self.runner.tick(11., self.frame))
        self.assertEqual(self.runner.shots, 1)
        self.runner.reset()
        self.assertEqual(self.runner.shots, 0)
        self.assertIsNone(self.runner.target)


class ModelSmokeTests(unittest.TestCase):
    def test_detector_runs_on_blank_frame_without_crash(self):
        detector = OnnxHeadBodyDetector(MODEL)
        frame = np.zeros((1080, 1920, 3), np.uint8)
        out = detector.detect(frame)
        self.assertIsInstance(out, list)

    def test_model_output_contract(self):
        import onnxruntime as ort
        session = ort.InferenceSession(str(MODEL), providers=['CPUExecutionProvider'])
        inp = session.get_inputs()[0]
        out = session.get_outputs()[0]
        self.assertEqual([int(v) for v in inp.shape[2:]], [320, 320])
        self.assertEqual(int(out.shape[1]), 300)
        self.assertEqual(int(out.shape[2]), 6)


if __name__ == '__main__':
    unittest.main()

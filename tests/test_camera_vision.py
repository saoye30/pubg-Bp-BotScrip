"""离线回归测试：不注册热键、不截屏、不发送真实输入。"""
from concurrent.futures import Future
from itertools import accumulate
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from core.camera import camera_steps, play_motion
from logic.bot import PUBGSmartMarkerV9


class CameraTests(unittest.TestCase):
    def steps(self, x, y=0, sway=4):
        return list(camera_steps(x, y, step_ms=6, scale=1, sway=sway))

    def test_exact_endpoint_and_monotone_time(self):
        for dx, dy in [(0, 0), (1, 0), (-7, 0), (200, 0), (-306, 0), (0, -1680), (40, 52)]:
            steps = self.steps(dx, dy)
            self.assertEqual((sum(x for _, x, _ in steps), sum(y for _, _, y in steps)), (dx, dy))
            self.assertTrue(all(a[0] < b[0] for a, b in zip(steps, steps[1:])))
            self.assertTrue(all(x * dx >= 0 for _, x, _ in steps))

    def test_arc_and_easing(self):
        steps = self.steps(300)
        self.assertLess(steps[0][1], steps[len(steps) // 2][1])
        self.assertLess(steps[-1][1], steps[len(steps) // 2][1])
        self.assertEqual(max(accumulate(y for _, _, y in steps)), 4)
        for seq in (self.steps(40), self.steps(300, sway=0)):
            self.assertTrue(all(y == 0 for _, _, y in seq))

    def test_interrupt_drops_remainder(self):
        send = Mock()
        self.assertFalse(play_motion([(0, 1, 0), (0, 2, 0)], send, lambda: send.called))
        send.assert_called_once_with(1, 0)

    def test_does_not_move_in_other_windows(self):
        bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        bot.pubg_hwnd, bot.is_paused, bot.check_interrupt = 1, False, Mock(return_value=False)
        with patch('core.mixins.win32gui.GetForegroundWindow', return_value=2), \
                patch('core.mixins.win32api.mouse_event') as send:
            self.assertFalse(bot.rotate_mouse_raw(120))
            send.assert_not_called()


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        self.frame = np.zeros((240, 400, 3), dtype=np.uint8)
        self.template = np.random.default_rng(42).integers(0, 256, (14, 12, 3), dtype=np.uint8)

    def test_map_requires_both_legend_and_stat_when_clock_missing(self):
        from core.task_plan import REFERENCE
        directory = REFERENCE/'client_files'/'images'
        legend, stat = [self.bot._load_img(directory/f'地图打开-{label}.png')
                        for label in ('特殊空投补给箱', '淘汰')]
        if not (directory/'地图打开-特殊空投补给箱.png').exists():
            self.skipTest('optional map templates unavailable')
        self.assertIsNotNone(legend)
        self.assertIsNotNone(stat)
        self.frame[10:10+stat.shape[0], 30:30+stat.shape[1]] = stat
        self.assertFalse(self.bot.find_image(self.frame, 'naozhong')[0])
        self.frame[80:80+legend.shape[0], 100:100+legend.shape[1]] = legend
        self.assertTrue(self.bot.find_image(self.frame, 'naozhong')[0])
        self.frame[:70] = 0
        self.assertFalse(self.bot.find_image(self.frame, 'naozhong')[0])

    def test_clock_match_does_not_need_optional_templates(self):
        self.bot.naozhong_template = self.template
        self.frame[100:114, 200:212] = self.template
        with patch.object(self.bot, '_map_labels') as fallback:
            self.assertTrue(self.bot.find_image(self.frame, 'naozhong')[0])
            fallback.assert_not_called()

    def test_roi_and_periodic_full_frame(self):
        self.bot._next_full_f = float('inf')
        self.frame[100:114, 200:212] = self.template
        self.assertGreater(self.bot._interaction_score(self.frame, self.template), .99)
        self.frame.fill(0)
        self.frame[:14, :12] = self.template
        self.assertLess(self.bot._interaction_score(self.frame, self.template), .72)
        self.assertGreater(self.bot._interaction_score(self.frame, self.template, verify=True), .99)
        self.bot._next_full_f = 0
        self.assertGreater(self.bot._interaction_score(self.frame, self.template), .99)

    def test_mask_preserved_only_if_needed(self):
        rgba = cv2.cvtColor(self.template, cv2.COLOR_BGR2BGRA)
        with patch('logic.bot.cv2.imread', return_value=rgba):
            template, mask = self.bot._load_template_with_mask('test')
            self.assertIsNone(mask)
            np.testing.assert_array_equal(template, self.template)
            rgba[0, 0, 3] = 0
            _, mask = self.bot._load_template_with_mask('test')
            np.testing.assert_array_equal(mask, rgba[:, :, 3])

    def test_no_backlog_or_stale_click(self):
        self.bot._endgame_scan = Future()
        self.bot._next_endgame = 0
        self.bot.running, self.bot.is_paused = True, False
        self.bot._endgame_pool = Mock()
        self.bot.find_image = Mock(return_value=(False, 0, None))
        self.assertFalse(self.bot.handle_endgame(self.frame, {}, moving=True))
        self.bot._endgame_pool.submit.assert_not_called()
        self.bot._endgame_scan.set_result('back')
        with patch.object(self.bot, '_human_click') as click:
            self.assertFalse(self.bot.handle_endgame(self.frame, {}, moving=True))
            click.assert_not_called()
        self.bot.find_image.assert_called_once()

    def test_batch_output_and_cpu_precision(self):
        self.bot._use_cuda = False
        self.bot.yolo_model = Mock()
        boxes = np.array([[10, 20, 40, 50, .85, 1], [0, 2, 4, 6, .9, 0]])
        self.bot.yolo_model.predict.return_value = [SimpleNamespace(boxes=SimpleNamespace(data=boxes))]
        self.assertEqual(list(self.bot._detections(self.frame)), boxes.tolist())
        kwargs = self.bot.yolo_model.predict.call_args.kwargs
        self.assertEqual(kwargs['device'], 'cpu')
        self.assertFalse(kwargs['half'])


if __name__ == '__main__':
    unittest.main()

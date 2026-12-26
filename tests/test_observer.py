"""离线声画提示测试：合成音频、框和模拟窗口，不连接游戏。"""
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from core.damage_mode import CLASS_BODY, CLASS_HEAD, Detection
from core.observer import Cue, Observer, SAMPLES, classify_stereo, describe, person_sectors
from logic.bot import PUBGSmartMarkerV9


class CueTests(unittest.TestCase):
    def setUp(self):
        self.pcm = np.full((SAMPLES, 2), .04, dtype=np.float32)
        self.scores = np.zeros(521, dtype=np.float32)

    def test_silence_noise_and_low_scores_are_not_people(self):
        self.scores[421] = .99
        self.assertIsNone(classify_stereo(self.pcm*0, self.scores, 10))
        self.scores[421] = .1
        self.scores[0] = .95
        self.assertIsNone(classify_stereo(self.pcm, self.scores, 10))
        self.assertIsNone(classify_stereo(self.pcm[:, 0], self.scores, 10))

    def test_only_footsteps_and_gunfire_trigger_audio_cues(self):
        expected = {48: '疑似脚步', 421: '疑似枪声', 422: '疑似枪声', 423: '疑似枪声'}
        for index in range(len(self.scores)):
            with self.subTest(index=index):
                self.scores.fill(0)
                self.scores[index] = .95
                cue = classify_stereo(self.pcm, self.scores, 10)
                self.assertEqual(cue.name if cue else None, expected.get(index))

    def test_stereo_sides_and_ambiguous_center(self):
        self.scores[48] = .8
        self.assertEqual(classify_stereo(self.pcm, self.scores, 10).side, '不明')
        self.pcm[:, 1] *= .25
        self.assertEqual(classify_stereo(self.pcm, self.scores, 10), Cue(10, '疑似脚步', '左'))
        self.scores[422] = .92
        self.assertEqual(classify_stereo(self.pcm[:, ::-1], self.scores, 10), Cue(10, '疑似枪声', '右'))

    def test_scene_only_is_not_a_person(self):
        cue = Cue(10, '疑似脚步', '左')
        scene = Cue(10, '门', '左')
        self.assertNotIn('人物', describe(10.1, cue, None, scene))
        self.assertNotIn('同侧', describe(10.1, cue, (10, {'右'}), scene))
        self.assertIn('同侧有门', describe(10.1, cue, (10, {'左'}), scene))
        self.assertNotIn('同侧', describe(10.1, cue, (9, {'左'}), scene))
        self.assertNotIn('人物', describe(12, cue, (10, {'左'}), scene))
        self.assertNotIn('脚步', describe(12, cue, (10, {'左'}), scene))

    def test_self_minimap_and_nonperson_filtered(self):
        boxes = [[25, 30, 50, 97, .9, 0], [86, 75, 99, 88, .9, 0],
                 [5, 30, 14, 54, .97, 1], [3, 42, 18, 50, .3, 0]]
        self.assertEqual(person_sectors(boxes, 100, 100), set())
        boxes += [[4, 14, 17, 39, .8, 0], [75, 10, 89, 44, .87, 0]]
        self.assertEqual(person_sectors(boxes, 100, 100), {'左', '右'})


class ObserverTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('win32process.GetWindowThreadProcessId', return_value=(0, 789)))
        self.proc = self.enterContext(patch('psutil.Process'))
        self.proc.return_value.name.return_value = 'TslGame.exe'
        self.focus = self.enterContext(patch('win32gui.GetForegroundWindow', return_value=123))
        self.enterContext(patch('builtins.print'))
        self.frame = np.zeros((100, 100, 3), dtype=np.uint8)

    def test_refuse_wrong_process(self):
        self.proc.return_value.name.return_value = 'Other.exe'
        with self.assertRaises(ValueError):
            Observer(123, False)

    def test_disabled_paused_and_unfocused_never_open_audio(self):
        bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        bot._input_lock = threading.RLock()
        bot.running, bot.pubg_hwnd = True, 123
        bot._ground_keys = None
        bot.observer, bot.observe_error, bot._use_cuda = None, '', False
        with patch('logic.bot.Observer') as factory:
            bot.observe_enabled = False
            bot._observe_frame(self.frame)
            bot.observe_enabled, bot.is_paused = True, True
            bot._observe_frame(self.frame)
            bot.is_paused = False
            self.focus.return_value = 321
            bot._observe_frame(self.frame)
            factory.assert_not_called()
            self.focus.return_value = 123
            bot._observe_frame(self.frame)
            factory.return_value.start.assert_called_once()
            bot.toggle_pause()
            factory.return_value.cancel.assert_called_once()
            bot.request_stop()
            self.assertFalse(bot.running)

    def test_stream_failure_has_no_fallback(self):
        obs = Observer(123, False)
        with patch('core.observer.SoundDetector'), patch('core.observer.game_audio', side_effect=OSError) as stream:
            obs._guard('音频', obs._audio)
        stream.assert_called_once_with(789)
        self.assertIn('音频提示不可用', obs.status())
        obs.close()

    def test_latest_frame_only_and_no_stale_status(self):
        obs = Observer(123, False)
        with patch('core.observer.time.monotonic', side_effect=[10, 10.1, 10.3]):
            for i in range(3):
                obs.submit(self.frame+i)
        self.assertTrue(np.all(obs.frame[1] == 2))
        obs.cancel()
        self.assertEqual(obs.status(), '观察已停止')
        obs.close()
        self.assertIsNone(obs.frame)

    def test_training_shared_detector_body_only_and_same_filters(self):
        frame = np.full((1080, 1920, 3), 128, dtype=np.uint8)
        obs = Observer(123, False)
        obs.training = True
        obs.training_detector = Mock()
        obs.training_detector.detect.return_value = [
            Detection(940, 448, 960, 470, .94, CLASS_HEAD),
            Detection(930, 470, 970, 580, .74, CLASS_BODY),
            Detection(460, 340, 980, 1080, .95, CLASS_BODY),
            Detection(1630, 810, 1780, 970, .9, CLASS_BODY),
            Detection(210, 440, 240, 540, .59, CLASS_BODY)]
        with patch('core.observer.time.monotonic', return_value=10.1), patch.object(obs, '_load_model') as load:
            self.assertEqual(obs.detect(frame, 10), [(930, 470, 970, 580, .74)])
            obs.training_detector.detect.assert_called_once_with(frame, frame_w=1920, frame_h=1080)
            self.assertEqual(obs.visual, (10, set()))
            obs.detect(frame, 10.1)
            self.assertEqual(obs.visual, (10.1, {'中'}))
            load.assert_not_called()

    def test_training_detail_replaces_small_central_false_positive_and_keeps_edges(self):
        obs = Observer(123, False)
        obs.training = True
        obs.training_detector = Mock()
        frame = np.zeros((1080, 1920, 3), np.uint8)
        obs.training_detector.detect.side_effect = [
            [Detection(1018, 480, 1072, 545, .70, CLASS_BODY),
             Detection(165, 475, 193, 525, .83, CLASS_BODY)],
            [Detection(292, 276, 322, 319, .85, CLASS_BODY),
             Detection(0, 300, 22, 375, .95, CLASS_BODY),
             Detection(600, 270, 613, 283, .95, CLASS_HEAD)]]
        with patch('core.observer.time.monotonic', return_value=10.05):
            boxes = obs.detect(frame, 10.)
        self.assertCountEqual(boxes, [(676, 492, 706, 535, .85), (165, 475, 193, 525, .83)])
        self.assertEqual(obs.training_detector.detect.call_args.args[0].shape, (648, 1152, 3))

    def test_training_empty_full_frame_gets_detail_but_stale_result_is_dropped(self):
        obs = Observer(123, False)
        obs.training = True
        obs.training_detector = Mock()
        obs.training_detector.detect.side_effect = [[], [Detection(292, 276, 322, 319, .85, CLASS_BODY)]]
        with patch('core.observer.time.monotonic', side_effect=[10., 10.05, 10.33]):
            self.assertEqual(obs.detect(np.zeros((1080, 1920, 3), np.uint8), 10.), [])
        self.assertEqual(obs.training_detector.detect.call_count, 2)
        self.assertIsNone(obs.visual)

    def test_training_detail_skipped_when_frame_budget_is_low(self):
        obs = Observer(123, False)
        obs.training = True
        obs.training_detector = Mock()
        obs.training_detector.detect.return_value = []
        with patch('core.observer.time.monotonic', return_value=10.25):
            self.assertEqual(obs.detect(np.zeros((1080, 1920, 3), np.uint8), 10.), [])
        obs.training_detector.detect.assert_called_once()

    def test_training_lazy_load_once_and_no_yolo_for_empty_or_head_only(self):
        obs = Observer(123, True)
        obs.training = True
        with patch('core.damage_mode.OnnxHeadBodyDetector') as create, \
                patch('core.observer.time.monotonic', return_value=10.1), patch.object(obs, '_load_model') as load:
            detector = create.return_value
            detector.detect.side_effect = [[], [Detection(5, 20, 15, 48, .9, CLASS_HEAD)]]
            self.assertEqual(obs.detect(self.frame, 10), [])
            self.assertEqual(obs.detect(self.frame, 10.1), [])
            create.assert_called_once()
            self.assertEqual(create.call_args.args[0].name, 'v26.onnx')
            detector.detect.assert_called_with(self.frame, frame_w=100, frame_h=100)
            load.assert_not_called()

    def test_normal_mode_and_failed_training_use_original_yolo(self):
        for cuda, size in ((False, 960), (True, 1536)):
            with self.subTest(cuda=cuda), patch('core.observer.time.monotonic', return_value=10.1):
                obs = Observer(123, cuda)
                self.assertFalse(obs.training)
                obs.training_detector = Mock()
                obs.training_detector.detect.side_effect = OSError('model unavailable')
                obs.model = Mock()
                result = Mock()
                result.boxes.data.tolist.return_value = [[5, 20, 15, 48, .9, 0]]
                obs.model.predict.return_value = [result]
                expected = [(5, 20, 15, 48, .9)]
                self.assertEqual(obs.detect(self.frame, 10), expected)
                obs.training_detector.detect.assert_not_called()
                obs.training = True
                self.assertEqual(obs.detect(self.frame, 10.05), expected)
                self.assertEqual(obs.detect(self.frame, 10.1), expected)
                obs.training_detector.detect.assert_called_once()
                self.assertEqual(obs.model.predict.call_count, 3)
                obs.model.predict.assert_called_with(self.frame, classes=[0], conf=.5, verbose=False,
                                                     imgsz=size, device=0 if cuda else 'cpu', half=cuda)

    def test_contact_preserves_cropped_box_only_for_melee(self):
        obs = Observer(123, False)
        obs.model = Mock()
        result = Mock()
        result.boxes.data.tolist.return_value = [[26, 56, 60, 100, .9, 0], [8, 4, 23, 63, .9, 1]]
        obs.model.predict.return_value = [result]
        self.assertEqual(obs.detect(self.frame, 10., close=True), [(26, 56, 60, 100, .9)])
        self.assertEqual(obs.model.predict.call_args.kwargs['imgsz'], 640)
        self.assertEqual(obs.detect(self.frame, 10.1), [])
        self.assertEqual(obs.visual[1], set())

    def test_training_discards_stale_frames_before_and_after_detection(self):
        obs = Observer(123, False)
        obs.training = True
        obs.training_detector = Mock()
        obs.training_detector.detect.return_value = [Detection(5, 20, 15, 48, .9, CLASS_BODY)]
        with patch('core.observer.time.monotonic', return_value=10.33):
            self.assertEqual(obs.detect(self.frame, 10), [])
            obs.training_detector.detect.assert_not_called()
        with patch('core.observer.time.monotonic', side_effect=[10.01, 10.33]):
            self.assertEqual(obs.detect(self.frame, 10), [])
        obs.training_detector.detect.assert_called_once()
        self.assertIsNone(obs.visual)
        self.assertEqual(obs.previous, set())

    def test_training_slow_load_failure_skips_yolo_for_expired_frame(self):
        obs = Observer(123, False)
        obs.training = True
        with patch('core.damage_mode.OnnxHeadBodyDetector', side_effect=ImportError), \
                patch('core.observer.time.monotonic', side_effect=[10.01, 10.33]), \
                patch.object(obs, '_load_model') as load:
            self.assertEqual(obs.detect(self.frame, 10), [])
            load.assert_not_called()
        self.assertIsNone(obs.visual)

    def test_two_visual_frames_required(self):
        obs = Observer(123, False)
        boxes = Mock()
        boxes.data.tolist.return_value = [[5, 20, 15, 48, .9, 0]]
        result = [SimpleNamespace(boxes=boxes)]
        def predict(*args, **kwargs):
            if model.predict.call_count == 1:
                obs.last_frame = -100
                obs.submit(self.frame)
            else:
                self.assertEqual(obs.visual[1], set())
                obs.cancel()
            return result
        with patch('ultralytics.YOLO') as create:
            model = create.return_value
            model.names = {0: 'person'}
            model.predict.side_effect = predict
            obs.submit(self.frame)
            obs._vision()
        self.assertEqual(obs.visual[1], {'左'})
        obs.close()

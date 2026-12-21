"""截图识别和导航测试：仅合成画面，不访问游戏。"""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from core.ground import DoorEntry, DoorPrompt, LocalRoute, detour_side
from main import DashboardApp


class DoorTests(unittest.TestCase):
    def setUp(self):
        folder = Path(__file__).resolve().parents[1] / 'image'
        self.key, self.push, self.close = [cv2.imread(str(folder / (name+'.png')))
                                          for name in ('F', 'door', 'door2')]
        self.detector = DoorPrompt(self.key, self.push, self.close)

    def scene(self, label=None, scale=.75):
        img = np.full((600, 1000, 3), 68, dtype=np.uint8)
        key = cv2.resize(self.key, None, fx=scale, fy=scale)
        img[310:310+len(key), 510:510+key.shape[1]] = key
        if label is not None:
            img[310:310+len(label), 559:559+label.shape[1]] = label
        return img

    def test_different_key_scales_and_verbs(self):
        for scale in (.75, 1., 1.15):
            self.assertEqual(self.detector.read(self.scene(self.push, scale)), 'push')
            self.assertEqual(self.detector.read(self.scene(self.close, scale)), 'close')

    def test_key_and_verb_must_be_together(self):
        self.assertIsNone(self.detector.read(self.scene()))
        frame = self.scene(self.push)
        frame[:, :555] = 0
        self.assertIsNone(self.detector.read(frame))
        self.assertIsNone(DoorPrompt(None, self.push, self.close).read(frame))


    def test_close_text_over_bright_ground(self):
        frame = self.scene(self.close)
        roi = frame[310:310+len(self.close), 559:559+self.close.shape[1]]
        right = roi[:, 40:]
        right[right < 128] = 155
        self.assertEqual(self.detector.read(frame), 'close')


class DoorEntryTests(unittest.TestCase):
    def test_open_door_on_approach_walk_then_seek_and_close(self):
        entry = DoorEntry(0, approaching=True)
        self.assertEqual(entry.update('close', .1), 'walk')
        self.assertEqual(entry.update(None, 1.), 'wait')
        self.assertEqual(entry.update(None, 1.3), 'turn')
        self.assertEqual(entry.update('close', 1.6), 'wait')
        self.assertEqual(entry.update('close', 1.7), 'close')
        self.assertEqual(entry.update('push', 2.), 'closed')

    def test_seek_timeout_no_blind_f(self):
        entry = DoorEntry(0, pushed=True)
        actions = [entry.update(None, i*.1) for i in range(40)]
        self.assertNotIn('close', actions)
        self.assertLessEqual(actions.count('turn'), 4)
        self.assertEqual(actions[-1], 'loot')

    def test_stuck_push_and_close_retries_are_bounded(self):
        entry = DoorEntry(0, pushed=True)
        self.assertEqual(entry.update('push', .1), 'wait')
        self.assertEqual(entry.update('push', 1.), 'retry')
        entry = DoorEntry(0)
        actions = [entry.update('close', t) for t in (.1, .3, 1.1, 1.2, 2.2)]
        self.assertEqual(actions, ['close', 'wait', 'wait', 'close', 'loot'])


class LocalRouteTests(unittest.TestCase):
    def setUp(self):
        self.route = LocalRoute()
        self.image = np.random.default_rng(3).integers(0, 255, (135, 240, 3), dtype=np.uint8)

    def test_static_scene_vault_then_both_sides_then_stop(self):
        actions = []
        for i in range(70):
            action = self.route.update(self.image, 1 + .27*i, True)
            if action and (not actions or actions[-1] != action):
                actions.append(action)
            if action == 'blocked':
                break
        self.assertEqual(actions[0], 'vault')
        self.assertEqual(set(actions[1:4:2]), {'a', 'd'})
        self.assertEqual(actions[2::2], ['resume', 'resume'])
        self.assertEqual(actions[-1], 'blocked')

    def test_motion_low_texture_and_released_keys_do_not_trigger(self):
        for i in range(20):
            self.assertIsNone(self.route.update(np.roll(self.image, 7*i, 1), 1+i*.3, True))
        for i in range(20):
            self.assertIsNone(self.route.update(self.image*0, 9+i*.3, True))
        for i in range(20):
            self.assertIsNone(self.route.update(self.image, 19+i*.3, i%4 != 0))

    def test_detour_prefers_clear_corridor_on_either_side(self):
        mask = np.zeros((135, 240), np.uint8)
        mask[46:100, 154:210] = self.image[46:100, 154:210, 0]
        self.assertEqual(detour_side(mask), 'a')
        self.assertEqual(detour_side(mask[:, ::-1]), 'd')

    def test_stop_clears_detour(self):
        self.route.side, self.route.until = 'd', 10
        self.assertIsNone(self.route.update(self.image, 4, False))
        self.assertIsNone(self.route.update(self.image, 5, True))


class HotkeyTests(unittest.TestCase):
    def setUp(self):
        app = self.app = DashboardApp.__new__(DashboardApp)
        app.root = Mock()
        app.root.focus_displayof.return_value = None
        app.test_btn = Mock()
        app.test_btn.cget.return_value = 'normal'
        app.auto_btn = Mock()
        app.auto_btn.cget.return_value = 'normal'
        app.controller = None
        app.started_at = app.closing = app.stopping = app._f8_down = app._f10_down = False
        app._keybinds_window = app._plan_window = None
        app.start_test, app.stop_run, app._append_log = Mock(), Mock(), Mock()
        self.user = self.enterContext(patch('main.ctypes.windll.user32'))
        self.user.FindWindowW.return_value = self.user.GetForegroundWindow.return_value = 11
        self.user.GetAsyncKeyState.return_value = 0x8000

    def test_hold_is_not_toggle_repeat(self):
        self.app._poll_f8()
        self.app.start_test.assert_called_once()
        self.app.started_at = 123
        self.app._poll_f8()
        self.app.stop_run.assert_not_called()
        self.user.GetAsyncKeyState.return_value = 0
        self.app._poll_f8()
        self.user.GetAsyncKeyState.return_value = 0x8000
        self.app._poll_f8()
        self.app._poll_f8()
        self.app.stop_run.assert_called_once()

    def test_no_start_during_initialization_or_unrelated_foreground(self):
        self.app.test_btn.cget.return_value = 'disabled'
        self.app._poll_f8()
        self.app._f8_down = False
        self.app.test_btn.cget.return_value = 'normal'
        self.user.GetForegroundWindow.return_value = 12
        self.app._poll_f8()
        self.app.start_test.assert_not_called()

    def test_f10_starts_auto_once_and_only_stops_an_auto_run(self):
        app = self.app
        app.controller = Mock(keybinds={}, running=True)
        app.start_auto = Mock()
        app.auto_btn.cget.return_value = 'normal'
        self.app._poll_f10()
        app.start_auto.assert_called_once()
        app.started_at = 10
        self.app._poll_f10()
        app.stop_run.assert_not_called()
        self.user.GetAsyncKeyState.return_value = 0
        self.app._poll_f10()
        self.user.GetAsyncKeyState.return_value = 0x8000
        app._auto_running = True
        self.app._poll_f10()
        app.stop_run.assert_called_once()

    def test_button_launches_without_second_hotkey(self):
        app = self.app
        app.controller = Mock(running=True)
        app._launch_worker = lambda title, fn: fn()
        DashboardApp.start_test(app)
        app.controller.start_auto_run.assert_called_once_with(training=True)
        self.user.GetAsyncKeyState.assert_not_called()

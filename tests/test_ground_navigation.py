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
    def test_open_door_needs_motion_and_two_indoor_frames(self):
        entry = DoorEntry(0, approaching=True)
        a, b = np.random.default_rng(5).integers(0, 255, (2, 135, 240, 3), dtype=np.uint8)
        with patch('core.buildings.indoors', return_value=True):
            self.assertEqual(entry.update('close', .1, a), 'walk')
            self.assertEqual(entry.update('close', .9, b), 'wait')
            self.assertEqual(entry.update(None, 1., b), 'inside')

    def test_close_once_only_after_crossing_and_stable_indoor_prompt(self):
        a, b = np.random.default_rng(7).integers(0, 255, (2, 135, 240, 3), dtype=np.uint8)
        for feedback, end in [('push', 1.3), ('close', 2.2), (None, 2.2)]:
            entry = DoorEntry(0, pushed=True)
            with self.subTest(feedback=feedback), patch('core.buildings.indoors', return_value=True):
                self.assertEqual(entry.update('close', .2, a), 'walk')
                self.assertEqual(entry.update('close', .9, b), 'wait')
                self.assertEqual(entry.update('close', 1., b), 'close')
                self.assertEqual(entry.update('close', 1.1, b), 'wait')
                self.assertEqual(entry.update(feedback, end, b), 'inside')

    def test_close_prompt_can_return_after_a_gap_at_threshold(self):
        a, b = np.random.default_rng(7).integers(0, 255, (2, 135, 240, 3), dtype=np.uint8)
        with patch('core.buildings.indoors', return_value=True):
            for final_prompt in ('close', None):
                entry = DoorEntry(8.9, approaching=True)
                self.assertEqual(entry.update('close', 9., a), 'walk')
                self.assertEqual(entry.update(None, 9.6, b), 'wait')
                self.assertEqual(entry.update(None, 9.7, b), 'wait')
                self.assertEqual(entry.update(final_prompt, 9.8, b), 'wait')
                if final_prompt:
                    self.assertEqual(entry.update('close', 9.9, b), 'close')
                else:
                    self.assertEqual(entry.update(None, 10.2, b), 'inside')

    def test_starting_indoors_beside_open_door_never_closes_it(self):
        entry = DoorEntry(0)
        with patch('core.buildings.indoors', return_value=True):
            self.assertEqual(entry.update('close', .1, None), 'wait')
            self.assertEqual(entry.update('close', .2, None), 'inside')

    def test_filter_window_upper_floor_and_clipped_door(self):
        from core.ground import door_candidate
        self.assertFalse(door_candidate(700, 300, 1080, 540, 1080))
        self.assertFalse(door_candidate(910, 120, 990, 300, 1080))
        self.assertTrue(door_candidate(930, 415, 990, 595, 1080))
        self.assertTrue(door_candidate(380, 0, 1380, 1080, 1080))

    def test_vertical_window_next_to_ground_level_door(self):
        from core.ground import marked_entrance
        window = dict(x=960, y=472, w=60, h=112)
        door = dict(x=1138, y=490, w=65, h=146)
        self.assertEqual(marked_entrance([], [window, door], 1920, True), (None, door))
        # 跟标的范围以外的另一栋楼不能排除当前候选。
        other = dict(door, x=1310)
        self.assertEqual(marked_entrance([], [window, other], 1920, True), (None, window))

    def test_menu_during_crossing_requires_fresh_proof_without_replaying_keys(self):
        a, b = np.random.default_rng(7).integers(0, 255, (2, 135, 240, 3), dtype=np.uint8)
        self.assertFalse(DoorEntry(0, pushed=True).interrupt(.7))
        with patch('core.buildings.indoors', return_value=True):
            for frame, expected in [(a, 'cancel'), (b, 'wait')]:
                entry = DoorEntry(0, pushed=True)
                self.assertEqual(entry.update('close', .1, a), 'walk')
                self.assertTrue(entry.interrupt(.8))
                self.assertTrue(entry.interrupt(1.))
                self.assertEqual(entry.update('close', 1.3, frame), expected)
                if expected == 'wait':
                    self.assertEqual(entry.update('close', 1.4, frame), 'inside')
            entry = DoorEntry(0, pushed=True)
            self.assertEqual(entry.update('close', .1, a), 'walk')
            self.assertTrue(entry.interrupt(.8))
            self.assertFalse(entry.interrupt(3.))

    def test_unchanged_doorframe_vetoes_sheltering_outside(self):
        entry = DoorEntry(0, pushed=True)
        frame = np.random.default_rng(5).integers(0, 255, (135, 240, 3), dtype=np.uint8)
        self.assertEqual(entry.update('close', .1, frame), 'walk')
        self.assertEqual(entry.update('close', 1.3, frame), 'blocked')

    def test_missing_open_prompt_never_walks_or_closes(self):
        entry = DoorEntry(0, pushed=True)
        self.assertEqual(entry.update(None, .1, None), 'wait')
        self.assertEqual(entry.update('push', .9, None), 'wait')
        self.assertEqual(entry.update(None, 1.3, None), 'retry')

    def test_open_door_alone_is_not_proof_of_entry(self):
        entry = DoorEntry(0)
        with patch('core.buildings.indoors', return_value=False):
            self.assertEqual(entry.update('close', .1, None), 'wait')
            self.assertEqual(entry.update('close', 1., None), 'retry')


class ExitTests(unittest.TestCase):
    def test_only_open_after_confirmation_then_cross(self):
        from core.ground import ShelterExit
        exit = ShelterExit(0)
        a, b = np.random.default_rng(3).integers(0, 255, (2, 135, 240, 3), dtype=np.uint8)
        prompts = [('push', 0), ('push', .1), ('push', .3), ('close', .5), ('close', .6), (None, 1), (None, 2)]
        with patch('core.buildings.indoors', return_value=False):
            actions = [exit.update(p, t, a if t < 1 else b) for p, t in prompts]
        self.assertEqual(actions, ['wait', 'open', 'wait', 'wait', 'walk', 'walk', 'outside'])

    def test_interior_door_or_blocked_threshold_is_not_an_exit(self):
        from core.ground import ShelterExit
        a, b = np.random.default_rng(7).integers(0, 255, (2, 135, 240, 3), dtype=np.uint8)
        for frame, indoor, expected in [(a, False, 'retry'), (b, True, 'retry'), (b, False, 'outside')]:
            exit = ShelterExit(0)
            with patch('core.buildings.indoors', return_value=indoor):
                self.assertEqual(exit.update('close', 0, a), 'wait')
                self.assertEqual(exit.update('close', .1, a), 'walk')
                self.assertEqual(exit.update(None, 1.4, frame), expected)

    def test_unconfirmed_door_never_walks(self):
        from core.ground import ShelterExit
        exit = ShelterExit(0)
        frame = np.zeros((135, 240, 3), dtype=np.uint8)
        self.assertEqual(exit.update(None, 0, frame), 'turn')
        self.assertEqual(exit.update('push', 7, frame), 'retry')


class LocalRouteTests(unittest.TestCase):
    def setUp(self):
        self.route = LocalRoute()
        self.image = np.random.default_rng(3).integers(0, 255, (135, 240, 3), dtype=np.uint8)

    def test_static_scene_back_then_both_sides_then_stop(self):
        actions = []
        for i in range(70):
            action = self.route.update(self.image, 1 + .27*i, True)
            if action and (not actions or actions[-1] != action):
                actions.append(action)
            if action == 'blocked':
                break
        self.assertEqual(actions.pop(0), 'vault')
        self.assertEqual(actions[::3], ['back', 'back', 'blocked'])
        self.assertEqual(set(actions[1::3]), {'a', 'd'})
        self.assertEqual(actions[2::3], ['resume', 'resume'])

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
        app.controller = Mock(running=True, is_paused=False)
        app._auto_running = False
        app.pause_btn, app._set_status = Mock(), Mock()
        app.started_at = app.closing = app.stopping = app._f8_down = app._f10_down = False
        app._plan_window = None
        app.start_test, app.stop_run, app._append_log = Mock(), Mock(), Mock()
        self.user = self.enterContext(patch('main.ctypes.windll.user32'))
        self.find_window = self.enterContext(patch('main.find_pubg_window', return_value=11))
        self.user.GetForegroundWindow.return_value = 11
        self.user.GetAsyncKeyState.return_value = 0x8000

    def test_launch_keys_fire_once_per_press_when_idle(self):
        app = self.app
        app.start_auto = Mock()
        for poll, start in ((app._poll_f8, app.start_test), (app._poll_f10, app.start_auto)):
            poll()
            poll()
            start.assert_called_once_with()

    def test_no_start_during_initialization_or_unrelated_foreground(self):
        self.app.test_btn.cget.return_value = 'disabled'
        self.app._poll_f8()
        self.app._f8_down = False
        self.app.test_btn.cget.return_value = 'normal'
        self.user.GetForegroundWindow.return_value = 12
        self.app._poll_f8()
        self.app.start_test.assert_not_called()

    def test_launch_keys_do_not_interrupt_active_or_paused_tasks(self):
        app = self.app
        app.start_auto = Mock()
        app.started_at = 10
        for auto in (False, True):
            for paused in (False, True):
                with self.subTest(auto=auto, paused=paused):
                    app._auto_running = auto
                    app.controller.is_paused = paused
                    for poll in (app._poll_f8, app._poll_f10):
                        self.user.GetAsyncKeyState.return_value = 0
                        poll()
                        self.user.GetAsyncKeyState.return_value = 0x8000
                        poll()
                        poll()
                    app.controller.toggle_pause.assert_not_called()
                    app.stop_run.assert_not_called()
                    app.start_auto.assert_not_called()
                    app.start_test.assert_not_called()

    def test_home_toggles_only_on_new_keypress(self):
        import win32con
        from logic.bot import PUBGSmartMarkerV9

        bot = Mock()
        bot._last_home_down = False
        bot._hotkey_stop.is_set.side_effect = [False] * 5 + [True]
        bot._key_down.side_effect = [True, True, False, True, True]
        with patch('logic.bot.time.sleep'):
            PUBGSmartMarkerV9._poll_hotkeys(bot)
        self.assertEqual(bot.toggle_pause.call_count, 2)
        self.assertEqual([c.args for c in bot._key_down.call_args_list], [(win32con.VK_HOME,)] * 5)

    def test_button_launches_pubg_when_window_is_not_ready(self):
        app = self.app
        app.controller = Mock(running=True)
        app.controller.bring_pubg_to_front.return_value = False
        app.controller._launch_or_wait_for_pubg.return_value = True
        app.controller.enter_training.return_value = False
        app._launch_worker = lambda title, fn: fn()
        with patch('main.AutoGameSession') as factory:
            DashboardApp.start_test(app)
            factory.return_value.begin.assert_called_once_with()
            factory.return_value.finish.assert_called_once_with()
        app.controller._launch_or_wait_for_pubg.assert_called_once_with(window_only=True)
        app.controller.enter_training.assert_called_once_with()
        app.controller.start_auto_run.assert_not_called()

    def test_f8_can_launch_from_dashboard_without_a_game_window(self):
        self.find_window.return_value = 0
        self.app.root.focus_displayof.return_value = self.app.root
        self.app._poll_f8()
        self.app.start_test.assert_called_once()

    def test_existing_lobby_never_starts_ground_actions(self):
        app = self.app
        app.controller = Mock(running=True)
        app.controller.enter_training.return_value = False
        app._launch_worker = lambda title, fn: fn()
        with patch('main.AutoGameSession') as factory:
            DashboardApp.start_test(app)
            factory.return_value.begin.assert_called_once_with()
            factory.return_value.finish.assert_called_once_with()
        app.controller._launch_or_wait_for_pubg.assert_not_called()
        app.controller.start_auto_run.assert_not_called()

    def test_button_launches_without_second_hotkey(self):
        app = self.app
        app.controller = Mock(running=True)
        app.controller.enter_training.return_value = True
        app._launch_worker = lambda title, fn: fn()
        with patch('main.AutoGameSession') as factory:
            DashboardApp.start_test(app)
            factory.return_value.begin.assert_called_once_with()
            factory.return_value.finish.assert_called_once_with()
        app.controller.start_auto_run.assert_called_once_with(training=True)
        self.user.GetAsyncKeyState.assert_not_called()

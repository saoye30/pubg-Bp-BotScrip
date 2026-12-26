"""截图识别和导航测试：仅合成画面，不访问游戏。"""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from core.ground import DoorEntry, DoorPrompt, LocalRoute, detour_side, run_with_obstacles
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

    def test_suspended_panels_and_grounded_doors_at_different_scales(self):
        from core.ground import door_candidate
        for scale in (1, 2 / 3):
            for box, expected in [
                ((800, 10, 1370, 770), False),   # 贴上沿，但窗台下仍有大片墙面
                ((800, 10, 1160, 760), False),   # 检测框收窄也不能放行
                ((900, 380, 1140, 810), False),  # 偏宽、悬空的完整封板窗
                ((900, 600, 1140, 960), False),  # 底沿低，但完整框过宽
                ((900, 550, 1140, 980), True),   # 同样宽高的框落地时可保留
                ((900, 720, 935, 835), True),    # 远门
                ((480, 580, 630, 920), True),    # 台阶上的门
                ((750, 0, 1250, 950), True),     # 上沿出画，门槛仍靠近地面
                ((600, 240, 1320, 1080), True),  # 下沿出画的近门
            ]:
                with self.subTest(scale=scale, box=box):
                    self.assertEqual(door_candidate(*(v * scale for v in box), 1080 * scale), expected)

    def test_raised_door_needs_steps_and_current_visual_evidence(self):
        from core.ground import stair_center, DoorTrack
        frame = np.full((1080, 1920, 3), 95, np.uint8)
        door = dict(x=995, y=433, w=200, h=600)
        cv2.rectangle(frame, (895, 133), (1095, 733), (45, 45, 45), -1)
        self.assertIsNone(stair_center(frame, door))
        for y in (745, 805, 865):
            cv2.rectangle(frame, (828, y), (1160, y+16), (160, 160, 160), -1)
        self.assertAlmostEqual(stair_center(frame, door), 994, delta=10)
        track = DoorTrack()
        track.update(frame, door, 0.)
        shifted = np.roll(frame, -30, axis=1)
        self.assertAlmostEqual(track.update(shifted, None, .1)['x'], 965, delta=6)
        self.assertIsNone(track.update(frame, None, .55))
        track.update(frame, door, 1.)
        self.assertIsNone(track.update(np.zeros_like(frame), None, 1.1))

    def test_oblique_window_is_wider_and_higher_than_adjacent_door(self):
        from core.ground import ground_level_doors, marked_entrance
        window = dict(x=990, y=750, w=75, h=136)
        door = dict(x=800, y=790, w=68, h=164)
        self.assertEqual(ground_level_doors([door, window]), [door])
        self.assertEqual(marked_entrance([], [window, door], 1920, True), (None, door))
        # 透视下远门也会更矮、位置更高，但宽度会相应缩小。
        far = dict(window, w=54)
        self.assertEqual(ground_level_doors([far, door]), [far, door])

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
    def test_side_prompt_is_not_a_forward_exit(self):
        from core.ground import ShelterExit, room_view
        inside, window, outside = np.random.default_rng(12).integers(0, 255, (3, 135, 240, 3), dtype=np.uint8)
        leaving = ShelterExit(0, room_view(inside))
        self.assertEqual(leaving.update(None, 0, inside), 'turn')
        self.assertEqual(leaving.update('close', .3, window), 'wait')
        self.assertEqual(leaving.update('close', .4, window), 'realign')
        self.assertEqual(leaving.update(None, .6, window), 'wait')
        self.assertEqual(leaving.update(None, .8, inside), 'reverse')
        self.assertEqual(leaving.update(None, 1, inside), 'reverse')
        with patch('core.buildings.indoors', return_value=False):
            self.assertEqual(leaving.update(None, 2.2, outside), 'outside')

    def test_reverse_requires_verified_opening_and_restored_heading(self):
        from core.ground import ShelterExit, room_view
        inside, window = np.random.default_rng(7).integers(0, 255, (2, 135, 240, 3), dtype=np.uint8)
        leaving = ShelterExit(0, room_view(inside))
        self.assertEqual(leaving.update(None, 0, inside), 'turn')
        self.assertEqual(leaving.update('push', .3, window), 'wait')
        self.assertEqual(leaving.update('push', .4, window), 'open')
        self.assertEqual(leaving.update('close', .6, window), 'wait')
        self.assertEqual(leaving.update('close', .7, window), 'realign')
        self.assertEqual(leaving.update(None, 2, window), 'retry')

    def test_room_probe_only_rechecks_after_moving_and_stops_on_return(self):
        from core.ground import RoomProbe, room_view
        original, moved = np.random.default_rng(99).integers(0, 255, (2, 135, 240, 3), dtype=np.uint8)
        with patch('core.buildings.indoors', return_value=True):
            probe = RoomProbe(room_view(original))
            self.assertEqual(probe.update(original, 0), 'w')
            self.assertEqual(probe.update(original, 1), 'stop')
            probe = RoomProbe(room_view(original))
            self.assertEqual(probe.update(original, 0), 'w')
            self.assertEqual(probe.update(moved, .4), 'w')
            self.assertEqual(probe.update(moved, 1), 'loot')
            self.assertEqual(probe.update(moved, 3), 's')
            self.assertEqual(probe.update(original, 3.8), 'stop')
        with patch('core.buildings.indoors', return_value=False):
            self.assertEqual(RoomProbe(room_view(original)).update(original, 0), 'stop')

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

    def test_distant_exit_needs_stable_floor_opening_then_a_fresh_prompt(self):
        from core.ground import ShelterExit, room_view
        from core.buildings import exit_opening
        reference = room_view(np.random.default_rng(9).integers(0, 255, (135, 240, 3), np.uint8))
        frame = np.full((270, 480, 3), 55, np.uint8)
        frame[149:181, 250:282] = 158  # 只到窗台，不是落地门洞。
        self.assertIsNone(exit_opening(frame))
        frame[181:222, 250:282] = 107
        self.assertAlmostEqual(exit_opening(frame), 266, delta=2)
        leaving = ShelterExit(0, reference)
        self.assertEqual(leaving.update(None, 0, frame), 'wait')
        self.assertEqual(leaving.update(None, .1, frame), 'aim')
        self.assertGreater(leaving.aim_dx, 0)
        centered = np.roll(frame, -26, axis=1)
        self.assertEqual(leaving.update(None, .3, centered), 'wait')
        self.assertEqual(leaving.update(None, .4, centered), 'approach')
        self.assertEqual(leaving.update(None, .6, centered), 'approach')
        self.assertEqual(leaving.update('close', .7, centered), 'wait')
        self.assertEqual(leaving.update('close', .8, centered), 'walk')
        leaving = ShelterExit(0, reference)
        self.assertEqual(leaving.update(None, 0, centered), 'wait')
        self.assertEqual(leaving.update(None, .1, centered), 'approach')
        self.assertEqual(leaving.update(None, .9, centered), 'wait')
        self.assertNotIn(leaving.update(None, 2, centered), ('approach', 'walk', 'outside'))
        frame[149:222, 250:282] = 150  # 单色墙板缺少纵深。
        self.assertIsNone(exit_opening(frame))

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
        self.low = np.full_like(self.image, 60)
        self.low[75:94, 70:170] = 180

    def test_static_scene_back_then_both_sides_then_stop(self):
        actions = []
        for i in range(70):
            action = self.route.update(self.image, 1 + .27*i, True)
            if action and (not actions or actions[-1] != action):
                actions.append(action)
            if action == 'blocked':
                break
        self.assertEqual(actions[::3], ['back', 'back', 'blocked'])
        self.assertEqual(set(actions[1::3]), {'a', 'd'})
        self.assertEqual(actions[2::3], ['resume', 'resume'])

    def test_external_stall_uses_only_the_view_after_backing(self):
        left_open = np.zeros_like(self.image)
        left_open[46:100, 154:210] = self.image[46:100, 154:210]
        for frame, expected in ((left_open, 'a'), (left_open[:, ::-1], 'd')):
            self.route.reset()
            self.assertEqual(self.route.update(frame[:, ::-1], 0, True, stuck=True), 'back')
            self.assertGreater(self.route.until, 0)
            self.assertEqual(self.route.update(self.low, .6, True, stuck=True), 'back')
            self.assertEqual(self.route.update(frame, .9, True), expected)
            self.assertGreater(self.route.until, .9)
            self.assertEqual(self.route.update(self.low, 1., True, stuck=True), expected)
            self.assertEqual(self.route.update(frame, self.route.until, True), 'resume')
            self.assertEqual(self.route.until, 0)

    def test_low_bar_vault_is_one_shot_then_both_sides_and_blocked(self):
        frame = cv2.resize(self.low, (1280, 720))
        route = self.route
        self.assertEqual(route.update(self.image, 0, True, stuck=True), 'back')
        self.assertEqual(route.update(frame, route.until, True), 'vault')
        self.assertEqual(route.until, 0)
        self.assertIsNone(route.update(frame, 1, True))
        sides = []
        for now in (2, 6):
            self.assertEqual(route.update(frame, now, True, stuck=True), 'back')
            sides.append(route.update(frame, route.until, True))
            self.assertEqual(route.update(frame, route.until, True), 'resume')
        self.assertEqual(set(sides), {'a', 'd'})
        self.assertEqual(route.update(frame, 10, True, stuck=True), 'blocked')
        self.assertEqual(route.until, 0)
        self.assertEqual(route.update(frame, 10.5, True, stuck=True), 'blocked')
        route.reset()
        self.assertEqual(route.update(frame, 11, True, stuck=True), 'back')
        self.assertEqual(route.update(frame, route.until, True), 'vault')

    def test_uncertain_obstacles_and_disabled_vault_only_detour(self):
        for name, rows, cols in [('blank', (0, 0), (0, 240)), ('wall', (20, 94), (70, 170)),
                                 ('seam', (75, 77), (70, 170)), ('step', (75, 135), (70, 170)),
                                 ('off-center', (75, 94), (10, 100))]:
            with self.subTest(name=name):
                frame = np.full_like(self.image, 60)
                frame[slice(*rows), slice(*cols)] = 180
                self.route.reset()
                self.assertEqual(self.route.update(self.low, 0, True, stuck=True), 'back')
                self.assertIn(self.route.update(frame, 1, True), ('a', 'd'))
        clutter = self.low.copy()
        clutter[42:72, 70:170] = self.image[42:72, 70:170]
        self.route.reset()
        self.assertEqual(self.route.update(self.low, 0, True, stuck=True), 'back')
        self.assertIn(self.route.update(clutter, 1, True), ('a', 'd'))

    def test_vault_can_be_disabled_at_any_point_during_retreat(self):
        for start, middle, end in ((False, True, True), (True, False, True), (True, True, False)):
            self.route.reset()
            self.assertEqual(self.route.update(self.low, 0, True, stuck=True, allow_vault=start), 'back')
            self.assertEqual(self.route.update(self.low, .5, True, allow_vault=middle), 'back')
            self.assertIn(self.route.update(self.low, 1, True, allow_vault=end), ('a', 'd'))

    def test_only_sustained_motion_rearms_vault(self):
        for samples, expected in ((2, ('a', 'd')), (5, ('vault',))):
            self.route.reset()
            self.assertEqual(self.route.update(self.low, 0, True, stuck=True), 'back')
            self.assertEqual(self.route.update(self.low, 1, True), 'vault')
            for i in range(samples):
                self.assertIsNone(self.route.update(np.roll(self.image, 7*i, 1), 2+i*.3, True))
            self.assertEqual(self.route.update(self.low, 4, True, stuck=True), 'back')
            self.assertIn(self.route.update(self.low, 5, True), expected)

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
        self.assertEqual(self.route.update(self.image, 3.8, True, stuck=True), 'back')
        self.assertIsNone(self.route.update(self.image, 4, False, stuck=True))
        self.assertEqual(self.route.until, 0)
        self.assertIsNone(self.route.update(self.image, 5, True))

    def test_timed_run_releases_back_before_forward_and_space_without_extending_run(self):
        bot = Mock()
        bot.check_interrupt.return_value = False
        bot._ground_input_allowed.return_value = True
        held, events = set(), []

        def move(key, down):
            if key != 'shift':
                events.append((key, down))
            (held.add if down else held.remove)(key)

        def press(key):
            self.assertIn('w', held)
            self.assertNotIn('s', held)
            events.append(key)

        bot.capture_game_screen.side_effect = lambda: (self.low if 's' in held else self.image, None)
        bot._ground_press.side_effect = press
        with patch('core.ground.time') as clock:
            clock.monotonic.return_value = 0.

            def advance(seconds):
                clock.monotonic.return_value += seconds
                self.assertLess(clock.monotonic.return_value, 3.12)

            clock.sleep.side_effect = advance
            self.assertTrue(run_with_obstacles(bot, move, 3.))
            self.assertGreaterEqual(clock.monotonic.return_value, 3.)
        self.assertFalse(held)
        bot._ground_press.assert_called_once_with('space')
        self.assertEqual(events, [('w', True), ('w', False), ('s', True), ('s', False),
                                  ('w', True), 'space', ('w', False)])

    def test_timed_run_interrupt_on_resuming_forward_cancels_space_and_releases_keys(self):
        bot = Mock()
        bot.check_interrupt.return_value = False
        bot._ground_input_allowed.return_value = True
        bot.capture_game_screen.return_value = (self.low, None)
        held = set()

        def move(key, down):
            (held.add if down else held.remove)(key)
            if key == 'w' and down and bot.capture_game_screen.called:
                bot.check_interrupt.return_value = True

        with patch('core.ground.time.sleep'), patch.object(LocalRoute, 'update', side_effect=['back', 'vault']):
            self.assertFalse(run_with_obstacles(bot, move, 3.))
        bot._ground_press.assert_not_called()
        self.assertFalse(held)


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

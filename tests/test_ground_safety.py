"""Offline safety checks: no real keyboard, mouse, game window or hooks."""
import threading
import unittest
from unittest.mock import Mock, patch, call

import cv2
import numpy as np
import win32con

from logic.bot import PUBGSmartMarkerV9


class GroundSafetyTests(unittest.TestCase):
    def setUp(self):
        self.bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        self.bot.running = True
        self.bot.is_paused = False
        self.bot.pubg_hwnd = 101
        self.bot.image_dir = 'image'
        self.bot._input_lock = threading.RLock()
        self.bot._ground_keys = dict.fromkeys(('w', 'shift', 'd'), False)
        self.foreground = self.enterContext(patch('logic.bot.win32gui.GetForegroundWindow', return_value=101))
        self.enterContext(patch('logic.bot.win32gui.IsIconic', return_value=False))
        self.down = self.enterContext(patch('logic.bot.pydirectinput.keyDown', return_value=True))
        self.up = self.enterContext(patch('logic.bot.pydirectinput.keyUp', return_value=True))
        self.press = self.enterContext(patch('logic.bot.pydirectinput.press'))
        self.event = self.enterContext(patch('logic.bot.win32api.keybd_event'))
        self.mouse = self.enterContext(patch('logic.bot.win32api.mouse_event'))
        self.focus = self.enterContext(patch('logic.bot.win32gui.SetForegroundWindow'))
        self.enterContext(patch('logic.bot.win32api.SetCursorPos'))
        self.enterContext(patch('builtins.print'))

    def test_alt_blocks_map_delete_and_right_click_without_releasing_user_keys(self):
        bot = self.bot
        bot.human_key_tap = Mock()
        bot.human_click = Mock()
        with patch('logic.bot.win32api.GetAsyncKeyState', return_value=-32768) as state:
            self.assertFalse(bot._ground_press('delete'))
            self.assertFalse(bot._map_right_click())
            self.assertEqual(state.call_args_list, [call(win32con.VK_MENU)] * 2)
        bot.human_key_tap.assert_not_called()
        bot.human_click.assert_not_called()
        self.up.assert_not_called()
        self.down.assert_not_called()

    def test_map_click_checks_alt_after_move_and_ignores_released_alt(self):
        bot = self.bot
        bot.human_click = Mock()
        with patch('logic.bot.win32api.GetAsyncKeyState', return_value=0) as state:
            def hold_alt(*args):
                state.return_value = 0x8000
            bot.human_move_cursor = Mock(side_effect=hold_alt)
            self.assertFalse(bot._map_right_click(300, 400))
            bot.human_click.assert_not_called()
            state.return_value = 1  # 仅低位记录曾经按过，现在已松开。
            self.assertTrue(bot._map_right_click())
        bot.human_click.assert_called_once_with(move=False, button='right')

    def test_verified_map_action_stops_if_alt_pressed_during_hover(self):
        bot = self.bot
        bot._wait_while_running = Mock(return_value=True)
        bot.human_click = Mock()
        action, info = ('房区', (900, 480)), {'map_offset': (435, 15)}
        bot.capture_game_screen = Mock(return_value=(object(), info))
        with patch('logic.bot.win32api.GetAsyncKeyState', return_value=0) as state, \
                patch('logic.bot.screen_point', return_value=action[1]), \
                patch('logic.bot.win32gui.GetCursorPos', return_value=action[1]):
            def verify(frame, current):
                state.return_value = 0x8000
                return action
            self.assertFalse(bot._click_verified_action(action, info, verify, direct=True, button='right'))
        bot.human_click.assert_not_called()
        self.mouse.assert_not_called()

    def test_pause_releases_only_held_keys(self):
        self.bot._set_ground_key('w', True)
        self.bot._set_ground_key('w', True)
        self.bot.toggle_pause()
        self.bot._set_ground_key('d', True)
        self.bot._ground_press('tab')
        self.bot.request_stop()
        self.down.assert_called_once_with('w')
        self.up.assert_called_once_with('w', _pause=False)
        self.press.assert_not_called()
        self.assertFalse(any(self.bot._ground_keys.values()))

    def test_landing_map_toggle_pauses_click_until_map_closes(self):
        self.bot._landing_pending = True
        self.bot._landing_map_open = False
        self.bot._landing_map_down = False
        self.bot._next_landing_click = 0
        self.bot._key_down = Mock(side_effect=[False, True, False, False])
        self.bot.human_click = Mock()
        self.bot._ground_input_allowed = Mock(return_value=True)
        with patch('logic.bot.pydirectinput.KEYBOARD_MAPPING', {'tab': 15, 'm': 50}), \
                patch('logic.bot.ctypes.windll.user32.MapVirtualKeyW', side_effect=lambda scan, _: scan):
            self.bot.check_landing_bag()
            self.assertTrue(self.bot._landing_map_open)
            self.bot._landing_tick(100)
        self.assertEqual(self.bot._key_down.call_args_list, [call(15), call(50)] * 2)
        self.bot.human_click.assert_not_called()

    def test_focus_loss_cancels_interaction(self):
        self.bot._set_ground_key('shift', True)
        self.foreground.return_value = 102
        self.assertFalse(self.bot._ground_interact())
        self.bot._ground_press('space')
        self.assertTrue(self.bot.running)
        self.assertTrue(self.bot.is_paused)
        self.event.assert_not_called()
        self.press.assert_not_called()
        self.up.assert_called_once_with('shift', _pause=False)

    def test_partial_failure_does_not_skip_other_keys(self):
        self.bot._ground_keys.update(w=True, d=True)
        self.up.side_effect = [RuntimeError('mock release failure'), True, True]
        self.bot.request_stop()
        self.assertTrue(self.bot._ground_keys['w'])
        self.assertFalse(self.bot._ground_keys['d'])
        self.bot.request_stop()
        self.assertEqual(self.up.call_args_list, [call(k, _pause=False) for k in ('w', 'd', 'w')])

    def test_background_waits_for_manual_resume_then_captures(self):
        bot = self.bot
        self.foreground.return_value = 102
        bot.check_interrupt = Mock(return_value=False)
        bot.capture_game_screen = Mock(side_effect=lambda: (bot.request_stop(), None))
        def resume(_):
            self.assertTrue(bot.running and bot.is_paused)
            bot.capture_game_screen.assert_not_called()
            bot.toggle_pause()
            self.assertTrue(bot.is_paused)
            self.foreground.return_value = 101
            self.assertFalse(bot._ground_input_allowed())
            bot.toggle_pause()
            self.assertFalse(bot.is_paused)
        with patch('time.sleep', side_effect=resume):
            bot.start_auto_run()
        bot.capture_game_screen.assert_called_once()
        self.mouse.assert_not_called()
        self.focus.assert_not_called()

    def test_minimized_game_stays_paused_until_home(self):
        bot = self.bot
        bot._set_ground_key('w', True)
        with patch('win32gui.IsIconic', return_value=True) as minimized:
            self.assertFalse(bot._ground_input_allowed())
            bot.toggle_pause()
            self.assertTrue(bot.running and bot.is_paused)
            minimized.return_value = False
            self.assertFalse(bot._ground_input_allowed())
            bot.toggle_pause()
            self.assertTrue(bot._ground_input_allowed())
        self.up.assert_called_once_with('w', _pause=False)

    def test_switch_during_cursor_motion_cancels_click_not_task(self):
        bot = self.bot
        bot._monitor_focus = True
        with patch('win32gui.GetCursorPos', return_value=(0, 0)), \
                patch('core.humanize.cursor_path', return_value=[(0, 1, 2), (0, 3, 4)]), \
                patch('win32api.SetCursorPos', side_effect=lambda _: setattr(self.foreground, 'return_value', 102)) as move, \
                patch('win32api.mouse_event') as mouse:
            self.assertFalse(bot.human_click(3, 4))
            move.assert_called_once_with((1, 2))
            mouse.assert_not_called()
        self.assertTrue(bot.running and bot.is_paused)

    def test_stop_while_waiting_for_focus(self):
        self.foreground.return_value = None
        with patch('time.sleep', side_effect=lambda _: self.bot.request_stop()):
            self.assertFalse(self.bot._wait_for_game_input())
        self.assertFalse(self.bot.running)

    def test_stop_during_capture_does_not_refocus_or_click(self):
        def capture():
            self.bot.request_stop()
            return None, None
        with patch.object(self.bot, 'capture_game_screen', side_effect=capture), \
                patch.object(self.bot, 'check_interrupt', return_value=False), \
                patch('logic.bot.time.time', side_effect=range(0, 5000, 60)):
            self.bot.start_auto_run()
        self.assertFalse(self.bot.running)
        self.assertFalse(self.bot.is_paused)
        self.focus.assert_not_called()
        self.mouse.assert_not_called()
        self.assertIsNone(self.bot._ground_keys)

    def test_interrupted_f_still_releases(self):
        # 按住 F 的过程中被中断，仍然必须把 F 松开（走 pydirectinput 的 SendInput 路径）
        with patch('logic.bot.time.sleep', side_effect=RuntimeError('cancel')):
            with self.assertRaises(RuntimeError):
                self.bot._ground_interact()
        self.down.assert_called_once_with('f', _pause=False)
        self.up.assert_called_once_with('f', _pause=False)

    def run_frames(self, times, *, training=True, boxes=(), compass=None, cursor=False, distances=None, images=None):
        bot = self.bot
        bot.yolo_model = Mock()
        bot.radar_templates = []
        bot._detections = Mock(return_value=boxes)
        bot._interaction_score = Mock(return_value=0.)
        bot._load_img = Mock(return_value=None)
        bot.find_target_on_compass = Mock(side_effect=compass) if compass else Mock(return_value=None)
        bot.get_radar_distance = Mock(return_value=None, side_effect=distances)
        bot.rotate_mouse_raw = Mock()
        bot.check_interrupt = Mock(return_value=False)
        bot.handle_endgame = Mock(return_value=False)
        bot._observe_frame = Mock()
        bot.observer = getattr(bot, 'observer', None)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        stamps = iter(times)
        clock = self.enterContext(patch('logic.bot.time.monotonic', return_value=10.))
        def capture():
            at = next(stamps, None)
            if at is None:
                bot.request_stop()
                return None, None
            clock.return_value = 10. + at
            return (next(images) if images is not None else frame), {}
        bot.capture_game_screen = capture
        with patch('logic.bot.cursor_visible', return_value=cursor), patch('logic.bot.time.sleep'):
            bot.start_auto_run(training=training)
        self.mouse.assert_not_called()
        self.assertIsNone(bot._ground_keys)

    def test_training_no_marker_walks_then_stops_sweeping(self):
        self.run_frames([0, .6, 1.3, 1.9, 2.5, 4, 15, 55])
        self.assertEqual(self.down.call_args_list, [call('w'), call('shift')])
        self.assertEqual(self.up.call_args_list, [call('w', _pause=False), call('shift', _pause=False)])
        self.assertEqual([c.args[0] for c in self.bot.rotate_mouse_raw.call_args_list], [220, -440, 220])
        self.assertEqual(self.bot._detections.call_count, 8)
        self.bot.get_radar_distance.assert_not_called()

    def test_training_door_visible_without_marker(self):
        self.run_frames([0, .1], boxes=[(930, 415, 990, 595, .89, 1)])
        self.bot.find_target_on_compass.assert_not_called()
        self.down.assert_any_call('w')
        self.down.assert_any_call('ctrl')

    def test_lost_edge_door_does_not_start_blind_walk(self):
        frames = iter([[(10, 220, 146, 934, .9, 1)], [(10, 220, 146, 934, .9, 1)], [], []])
        class Replay:
            def __iter__(self):
                return iter(next(frames))
        with patch('logic.bot.facade', return_value=None):
            self.run_frames([0, .1, .2, .3], boxes=Replay())
        self.down.assert_not_called()

    def test_training_toilet_visible_without_marker(self):
        self.run_frames([0, .1], boxes=[(875, 415, 1045, 595, .9, 0)])
        self.bot.find_target_on_compass.assert_not_called()
        self.down.assert_any_call('w')

    def test_training_marker_after_wait_restarts_navigation(self):
        point = [None]*5 + [960]
        with patch('logic.bot.HumanAim.update', return_value=0):
            self.run_frames([0, 1.3, 1.9, 2.5, 4, 9], compass=point)
        self.down.assert_any_call('shift')
        self.assertEqual(self.down.call_args_list.count(call('w')), 2)

    def test_training_open_menu_suppresses_movement(self):
        self.run_frames([0, 1, 5], cursor=True)
        self.down.assert_not_called()
        self.bot.rotate_mouse_raw.assert_not_called()
        self.bot._detections.assert_not_called()

    def test_real_match_door_without_marker(self):
        self.run_frames([0, .1], training=False, boxes=[(930, 415, 990, 595, .89, 1)])
        self.bot.get_radar_distance.assert_not_called()
        self.bot.find_target_on_compass.assert_not_called()
        self.down.assert_any_call('w')

    def test_real_match_visual_toilet_overrides_wrong_waypoint(self):
        # 实际截图中归一化到 1920×1080 的厕所框，标点在右侧。
        self.run_frames([0, .1, .2], training=False, boxes=[(872, 560, 1015, 695, .804, 0)],
                        compass=[1340]*3)
        self.bot.find_target_on_compass.assert_not_called()
        self.bot.get_radar_distance.assert_not_called()
        self.down.assert_any_call('w')
        self.down.assert_any_call('shift')

    def test_distant_jump_pin_is_not_deleted_or_overridden_by_an_unrelated_door(self):
        self.bot.initial_target_coords = (440, 510)
        with patch('logic.bot.LandingMap.remark') as mark:
            self.run_frames([0, 1, 2], training=False, compass=[960]*3, distances=[180, 104, 79],
                            boxes=[(930, 415, 990, 595, .89, 1)])
        mark.assert_not_called()
        self.down.assert_any_call('w')
        self.assertEqual(self.bot.get_radar_distance.call_count, 3)

    def test_landing_refines_only_after_reaching_jump_area(self):
        from core.landing_map import House
        bot = self.bot
        bot.initial_target_coords = (440, 510)
        bot.current_target_id = 77
        with patch('logic.bot.LandingMap.remark', return_value=House((580, 621), (470, 530), 82)) as mark:
            self.run_frames([0, 1, 2, 3, 4, 5], training=False, compass=[960]*6, distances=[160, 57, 54, 52, 90, 75])
        mark.assert_called_once()
        self.assertEqual(mark.call_args.args[0].excluded[0], (440, 510))
        self.assertIsNone(bot.initial_target_coords)
        self.assertEqual(bot.current_target_id, 82)
        self.down.assert_any_call('w')

    def test_landing_distance_uses_nearby_disk_not_capture_center(self):
        bot = self.bot
        bot.mm_offset_x, bot.mm_offset_y, bot.mm_size_adjust = -25, -10, 0
        frame = np.zeros((1080, 1920, 3), np.uint8)
        radar = frame[596:1049, 1442:1895]
        cv2.circle(radar, (215, 224), 9, (0, 230, 255), -1)
        pin = np.zeros((21, 21, 3), np.uint8)
        cv2.circle(pin, (10, 8), 6, (0, 230, 255), 1)
        cv2.line(pin, (10, 14), (10, 19), (0, 230, 255), 1)
        radar[187:208, 196:217] = pin
        bot.radar_templates = [dict(template=pin, mask=None)]
        self.assertAlmostEqual(bot.get_radar_distance(frame), 35.23, places=2)  # 飞行保持原算法
        self.assertAlmostEqual(bot.get_radar_distance(frame, landing=True), 28.46, places=2)
        self.assertEqual(bot._radar_offset(frame, roof=True), (-9, -17))
        cv2.circle(radar, (230, 245), 9, (0, 230, 255), -1)
        self.assertAlmostEqual(bot.get_radar_distance(frame, landing=True), 35.23, places=2)
        self.assertIsNone(bot._radar_offset(frame, roof=True))

    def test_landed_at_jump_does_not_walk_before_zoom(self):
        self.bot.initial_target_coords = (285, 679)
        with patch('logic.bot.LandingMap.remark', return_value=None) as mark:
            self.run_frames([0, 1, 2, 3], training=False, compass=[960]*4, distances=[28]*4)
        mark.assert_called_once()
        self.assertTrue(self.bot.get_radar_distance.call_args_list[0].kwargs['landing'])
        self.down.assert_not_called()

    def test_landing_inside_old_radius_walks_toward_pin_before_refining(self):
        self.bot.initial_target_coords = (629, 636)
        with patch('logic.bot.LandingMap.remark') as mark:
            self.run_frames([0, 1, 2], training=False, compass=[987]*3, distances=[38, 38, 36])
        mark.assert_not_called()
        self.down.assert_any_call('w')
        self.assertNotIn(call('shift'), self.down.call_args_list)

    def test_failed_remark_does_not_follow_visible_old_pin(self):
        self.bot.initial_target_coords = (500, 500)
        with patch('logic.bot.LandingMap.remark', return_value=None) as mark:
            self.run_frames([0, 1, 2, 3, 4, 7, 8, 12, 13, 16], training=False, compass=[960]*10, distances=[30]*10,
                            boxes=[(930, 415, 990, 595, .89, 1)])
        self.bot._detections.assert_not_called()
        self.assertEqual(mark.call_count, 3)
        self.down.assert_not_called()
        self.bot.rotate_mouse_raw.assert_not_called()

    def test_yolo_overlay_updates_while_training_area_route_suppresses_actions(self):
        from core.landing_map import House, HouseRoute
        route = self.bot._training_route = HouseRoute(coarse=True)
        route.marked(House((600, 600), (665, 654)), 10.)
        self.bot.yolo_overlay_enabled = True
        self.bot.yolo_overlay_sink = Mock()
        boxes = [(10, 20, 90, 120, .71, 0)]
        self.bot._detections = Mock(return_value=boxes)
        self.run_frames([0, .2], training=True, boxes=boxes, compass=[960, 960], distances=[120, 118])
        self.bot.yolo_overlay_sink.assert_called_once()
        self.assertEqual(self.bot.yolo_overlay_sink.call_args.args[0], boxes)

    def test_training_approaches_area_then_marks_and_follows_one_house_before_detection(self):
        from core.landing_map import House, HouseRoute
        route = self.bot._training_route = HouseRoute(coarse=True)
        route.marked(House((600, 600), (665, 654)), 10.)
        def remark(current):
            self.assertIs(current, route)
            self.assertFalse(current.coarse)
            self.assertFalse(any(self.bot._ground_keys.values()))
            self.bot._detections.assert_not_called()
            current.marked(House((550, 545), (650, 620)), 13.)
            return True
        self.bot.prepare_training_map = Mock(side_effect=remark)
        # 边上的大门比正对精标的门更大，不能抢走目标。
        boxes = [(200, 250, 450, 800, .95, 1), (930, 415, 990, 595, .89, 1)]
        with patch('logic.bot.facade', return_value=None) as wall, \
                patch('logic.bot.indoors', return_value=False) as indoor:
            self.run_frames(list(range(9)), boxes=boxes, compass=[960]*9,
                            distances=[120, 56, 53, 82, 18, 16, 15, 13, 10])
        self.bot.prepare_training_map.assert_called_once_with(route)
        self.assertEqual(self.bot._detections.call_count, 2)
        indoor.assert_not_called()
        wall.assert_not_called()
        self.down.assert_any_call('ctrl')
        self.assertEqual(route.excluded, [(650, 620)])

    def test_training_detour_resumes_original_pin_without_total_timeout(self):
        from core.landing_map import HouseRoute
        route = self.bot._training_route = HouseRoute.from_waypoint((685, 706), 10.)
        self.bot.prepare_training_map = Mock(return_value=False)
        with patch('logic.bot.LocalRoute.update', side_effect=[None, 'back', 'a', 'resume', None, None, None]):
            self.run_frames([10, 12, 13, 15, 15.1, 16, 17], compass=[960]*7, distances=[119, 119, 120, 121, 122, 121, 121])
        self.bot.prepare_training_map.assert_not_called()
        self.assertTrue(route.active)
        self.assertEqual(route.closest, 122)
        self.assertEqual(route.started, 10.)
        self.assertTrue(route.follow(160., 95, True))

    def test_training_scene_pin_requires_radar_and_two_consistent_frames(self):
        from core.landing_map import HouseRoute
        self.bot._training_route = HouseRoute.from_waypoint((665, 654), 10.)
        def frames():
            # 无测距、跳变或单帧黄点均不走；连续确认后恢复，消失后立即松键。
            for i, moving in enumerate((False, False, False, True, False)):
                yield i * .1
                self.assertEqual(self.bot._ground_keys['w'], moving)
        with patch('logic.bot.scene_pin_x', side_effect=[710, 960, 962, None]) as pin:
            self.run_frames(frames(), distances=[None, 120, 120, 119, 118])
        self.assertEqual(pin.call_count, 4)

    def run_training_house_takeover(self, *, hide_pin):
        from itertools import count
        from core.landing_map import House, HouseRoute
        bot = self.bot
        route = bot._training_route = HouseRoute()
        house = House((600, 600), (665, 654))
        route.marked(house, 10.)
        bot.prepare_training_map = Mock(return_value=False)
        bot.solo_enabled, bot.observe_enabled = True, False
        bot.observer = Mock()
        bot.observer.stop.is_set.return_value = False
        bot.observer.detect.return_value = []
        bot.human_click = Mock()

        def equip(play, *, check_only):
            self.assertTrue(check_only)
            play.weapon = ('2', 'AKM')

        resumed = []

        def frames():
            ticks = count(0., .25)
            bot.find_target_on_compass.return_value = 960
            bot.get_radar_distance.return_value = 40
            yield next(ticks)  # 核验武器
            yield next(ticks)
            self.assertTrue(bot._ground_keys['w'])

            # 偏离准星的人物连续接管 16 秒，每帧仍在 320ms 有效期内。
            bot.observer.detect.return_value = [(1100, 420, 1180, 640, .95)]
            if hide_pin:
                bot.find_target_on_compass.return_value = None
            for _ in range(64):
                yield next(ticks)
                self.assertFalse(bot._ground_keys['w'])

            bot.observer.detect.return_value = []
            if hide_pin:
                for _ in range(4):
                    yield next(ticks)
                    self.assertFalse(bot._ground_keys['w'])
                bot.find_target_on_compass.return_value = 960
            # 原标重新可见，距离仍为 40；继续回放超过精标重试间隔。
            for _ in range(6):
                yield next(ticks)
                resumed.append(bot._ground_keys['w'])

        with patch('logic.solo.cursor_visible', return_value=False), \
                patch('logic.bot.SoloPlay.loot', autospec=True, side_effect=equip) as loot:
            self.run_frames(frames(), training=True)
        loot.assert_called_once()
        bot.prepare_training_map.assert_not_called()
        self.assertIs(bot._training_route, route)
        self.assertTrue(route.active)
        self.assertEqual(resumed, [True] * 6)
        self.assertEqual(route.waypoint, house.world)
        self.assertEqual(self.down.call_args_list.count(call('w')), 2)

    def test_training_resumes_same_house_after_long_person_takeover(self):
        self.run_training_house_takeover(hide_pin=False)

    def test_training_waits_for_pin_to_reappear_after_long_person_takeover(self):
        self.run_training_house_takeover(hide_pin=True)

    def test_training_lost_pin_rechecks_training_map_without_visual_fallback(self):
        from core.landing_map import House, HouseRoute
        route = self.bot._training_route = HouseRoute()
        route.marked(House((600, 600), (665, 654)), 10.)
        self.bot.prepare_training_map = Mock(return_value=False)
        with patch('logic.bot.LandingMap.remark') as formal:
            self.run_frames([0, 7.1, 8.2, 8.3], training=True)
        self.bot.prepare_training_map.assert_called_once_with(route)
        self.assertEqual(route.excluded, [(665, 654)])
        self.bot._detections.assert_not_called()
        formal.assert_not_called()

    def test_formal_fine_pin_suppresses_doors_and_loot_until_close_and_aligned(self):
        from core.landing_map import House
        self.bot.initial_target_coords = (440, 510)
        with patch('logic.bot.LandingMap.remark', return_value=House((580, 621), (470, 530))) as mark, \
                patch('logic.bot.DoorPrompt.read', return_value='push') as prompt, \
                patch('logic.bot.facade') as wall, patch('logic.bot.indoors') as indoor:
            self.run_frames(list(range(9)), training=False, boxes=[(930, 415, 990, 595, .89, 1)],
                            compass=[960, 960, 960, 960, 1290, 1260, 960, 960],
                            distances=[150, 50, 45, 100, 18, 16, 19, 18])
        mark.assert_called_once()
        for check in (self.bot._detections, self.bot._interaction_score, prompt, wall, indoor):
            check.assert_not_called()
        self.down.assert_any_call('w')

    def test_no_entrance_reselects_after_timeout_not_on_arrival_or_outdoor_prompt(self):
        from core.landing_map import House, HouseRoute
        route = self.bot._training_route = HouseRoute()
        route.marked(House((582, 600), (680, 615)), 10.)
        self.bot.prepare_training_map = Mock(return_value=False)
        with patch('logic.bot.training_radar_offset', return_value=(-12, 4)), \
                patch('logic.bot.facade', return_value=None), patch('logic.bot.indoors', return_value=True), \
                patch('core.buildings.indoors', return_value=True), patch('logic.bot.RoomInventory') as room:
            self.run_frames([0, 1, 2, 3, 4, 5, 6, 19, 23, 24, 45, 46], distances=[17]*12, compass=[960]*12)
        self.bot._interaction_score.assert_not_called()
        room.assert_not_called()
        self.assertEqual(self.bot._detections.call_count, 8)
        self.down.assert_any_call('d')
        self.bot.prepare_training_map.assert_called_once_with(route)
        self.assertEqual(route.excluded, [(680, 615)])
        self.assertFalse(route.at_house)

    def test_orbit_releases_strafe_and_walks_to_door_before_f_appears(self):
        from core.landing_map import House, HouseRoute
        route = self.bot._training_route = HouseRoute()
        route.marked(House((582, 600), (680, 615)), 10.)
        def frames():
            yield from (0, 1, 2, 3)
            self.assertTrue(self.bot._ground_keys['d'])
            self.bot._detections.return_value = [(910, 420, 1010, 710, .94, 1)]
            yield 4
            self.assertTrue(self.bot._ground_keys['w'])
            self.assertFalse(self.bot._ground_keys['d'])
            self.assertFalse(self.bot._ground_keys['s'])
            self.assertNotIn(call('f', _pause=False), self.down.call_args_list)
            yield 4.5
            self.assertFalse(any(self.bot._ground_keys.values()))
            yield 4.7
        with patch('logic.bot.training_radar_offset', return_value=(-11, 0)), \
                patch('logic.bot.facade', return_value=None), \
                patch('logic.bot.DoorPrompt.read', side_effect=[None, None, 'push', 'push']):
            self.run_frames(frames(), compass=[960]*5, distances=[17]*3)
        self.assertEqual(self.down.call_args_list.count(call('f', _pause=False)), 1)

    def test_sticky_door_box_cannot_cancel_lap_and_only_confirmed_push_opens(self):
        from core.landing_map import House, HouseRoute
        route = self.bot._training_route = HouseRoute()
        route.marked(House((582, 600), (680, 615)), 10.)
        self.bot.prepare_training_map = Mock(return_value=False)
        def replay():
            yield from range(13)
            self.assertTrue(self.bot._ground_keys['d'])
            self.assertNotIn(call('f', _pause=False), self.down.call_args_list)
            yield 13
            self.assertFalse(any(self.bot._ground_keys.values()))
            yield 13.2
        with patch('logic.bot.DoorPrompt.read', side_effect=[None]*10 + ['push', 'push']):
            self.run_frames(replay(), boxes=[(810, 210, 1110, 840, .91, 1)],
                            distances=[12]*15, compass=[960]*15)
        self.assertEqual(self.down.call_args_list.count(call('f', _pause=False)), 1)
        self.bot.prepare_training_map.assert_not_called()

    def test_lap_finishes_before_next_mark_and_releases_keys(self):
        from core.landing_map import House, HouseRoute
        route = self.bot._training_route = HouseRoute()
        route.marked(House((582, 600), (680, 615)), 10.)
        offsets = [(11, 0), (8, -8), (0, -11), (-8, -8), (-11, 0), (-8, 8), (0, 11), (8, 8), (11, 0)]
        def remark(current):
            self.assertIs(current, route)
            self.assertFalse(any(self.bot._ground_keys.values()))
            return False
        self.bot.prepare_training_map = Mock(side_effect=remark)
        with patch('logic.bot.training_radar_offset', side_effect=offsets) as radar, \
                patch('logic.bot.facade', return_value=None):
            self.run_frames(range(14), distances=[17]*3, compass=[960]*12)
        self.assertEqual(radar.call_count, len(offsets))
        self.bot.prepare_training_map.assert_called_once_with(route)
        self.down.assert_any_call('d')
        self.assertNotIn(call('f', _pause=False), self.down.call_args_list)

    def test_formal_dim_compass_needs_live_radar_and_unique_tip(self):
        from core.landing_map import House
        self.bot.initial_target_coords = (440, 510)
        frame = np.zeros((1080, 1920, 3), np.uint8)
        frame[32:36, 954:964] = (90, 180, 190)
        frame[36:38, 957:961] = (90, 180, 190)
        duplicate = frame.copy()
        duplicate[:, 1050:1070] = frame[:, 950:970]
        def times():
            yield from range(5)
            self.assertTrue(self.bot._ground_keys['shift'])
            yield 5
            self.assertTrue(self.bot._ground_keys['w'])
            self.assertTrue(self.bot._ground_keys['shift'])
            yield 6
            self.assertFalse(self.bot._ground_keys['w'])
            yield 7
            self.assertFalse(self.bot._ground_keys['w'])
        with patch('logic.bot.LandingMap.remark', return_value=House((580, 621), (470, 530))):
            self.run_frames(times(), training=False, compass=[960]*4+[None]*3,
                            distances=[150, 50, 45, 80, 39, 38, None], images=iter([frame]*6+[duplicate, frame]))

    def test_formal_ctrl_only_for_doors_not_travel_between_houses(self):
        from core.landing_map import House
        self.bot.initial_target_coords = (440, 510)
        self.bot._radar_offset = Mock(return_value=(-12, 0))
        def times():
            yield from range(8)
            self.assertTrue(self.bot._ground_keys['d'])
            self.bot._detections.return_value = [(895, 133, 1095, 733, .81, 1)]
            yield 8
            self.assertTrue(self.bot._ground_keys['w'])
            self.assertFalse(self.bot._ground_keys['d'])
            self.assertTrue(self.bot._ground_keys['ctrl'])
            yield from (50, 50.1)  # 第一栋找门超时，重标第二栋前必须松键。
            self.assertFalse(any(self.bot._ground_keys.values()))
            self.up.assert_any_call('ctrl', _pause=False)
            for t in (51, 52, 53):
                yield t
                self.assertTrue(self.bot._ground_keys['w'])
                self.assertFalse(self.bot._ground_keys['ctrl'])
                self.assertEqual(self.bot._ground_keys['shift'], t < 53)
            yield from (54, 55, 56)
            self.assertTrue(self.bot._ground_keys['w'])
            self.assertTrue(self.bot._ground_keys['ctrl'])
            self.assertFalse(self.bot._ground_keys['shift'])
        targets = [House((580, 621), (470, 530)), House((612, 480), (510, 472))]
        with patch('logic.bot.LandingMap.remark', side_effect=targets) as mark, \
                patch('logic.bot.facade', return_value=None):
            frame = np.full((1080, 1920, 3), 95, np.uint8)
            for y in (745, 805, 865):
                cv2.rectangle(frame, (828, y), (1160, y+16), (160, 160, 160), -1)
            self.run_frames(times(), training=False, compass=[960]*17, images=iter([frame]*17),
                            distances=[150, 50, 45, 80, 12, 12, 90, 39, 28, 16, 15])
        self.assertEqual(mark.call_count, 2)
        self.assertEqual(self.down.call_args_list.count(call('ctrl')), 2)

    def test_fine_pin_measures_from_player_then_searches_even_without_a_wall_box(self):
        from core.landing_map import House
        self.bot.initial_target_coords = (440, 510)
        self.bot._radar_offset = Mock(side_effect=[(-4, -2)] + [(-10, -2)]*6)
        with patch('logic.bot.LandingMap.remark', return_value=House((580, 621), (470, 530))) as mark, \
                patch('logic.bot.facade', return_value=None):
            self.run_frames(list(range(12)), training=False, compass=[960]*12,
                            distances=[150, 50, 45, 80, 12, 12, 12, 12, 12, 12, 12])
        self.assertTrue(self.bot.get_radar_distance.call_args.kwargs['landing'])
        self.down.assert_any_call('s')
        self.down.assert_any_call('d')
        mark.assert_called_once()
        self.assertNotIn(call('f', _pause=False), self.down.call_args_list)

    def test_open_door_without_crossing_cannot_start_automatic_room_search(self):
        from core.landing_map import House, HouseRoute
        route = self.bot._training_route = HouseRoute()
        route.marked(House((582, 600), (680, 615)), 10.)
        with patch('logic.bot.DoorPrompt.read', return_value='close') as door, \
                patch('logic.bot.indoors', return_value=True), patch('core.buildings.indoors', return_value=True), \
                patch('logic.bot.RoomInventory') as room:
            self.run_frames([0, 1, 2, 3, 3.1, 3.2, 3.3], compass=[960]*3, distances=[17]*3)
        self.assertEqual(door.call_count, 4)
        room.assert_not_called()
        self.down.assert_not_called()

    def test_automatic_pin_opens_room_inventory_only_after_door_crossing(self):
        from core.landing_map import House, HouseRoute
        route = self.bot._training_route = HouseRoute()
        route.marked(House((582, 600), (680, 615)), 10.)
        sides = np.eye(50, dtype=np.uint8) * 255
        with patch('logic.bot.DoorPrompt.read', side_effect=['push', 'push', 'close', 'close', None]), \
                patch('logic.bot.DoorEntry._sides', side_effect=[(sides,)*2, (np.fliplr(sides),)*2]), \
                patch('core.buildings.indoors', return_value=True), patch('logic.solo.cursor_visible', return_value=False):
            self.run_frames([0, 1, 2, 3, 3.1, 3.55, 4.5, 4.6, 4.9, 5], compass=[960]*3, distances=[17]*3)
        self.assertEqual(self.down.call_args_list, [call('f', _pause=False), call('w'), call('tab', _pause=False)])
        self.bot._interaction_score.assert_not_called()

    def test_auto_pin_loss_stops_instead_of_walking_blind(self):
        from core.landing_map import HouseRoute
        self.bot._training_route = HouseRoute.from_jump((600, 600), 10.)
        self.run_frames([0, .3, 1, 2], compass=[None]*4, distances=[30]*4)
        self.down.assert_not_called()
        self.bot.rotate_mouse_raw.assert_not_called()
        self.assertTrue(self.bot._training_route.coarse)

    def test_close_house_walks_and_resource_fallback_does_not_steal_pin(self):
        from core.landing_map import House
        self.bot.initial_target_coords = (440, 510)
        self.bot._resource_walker = Mock(screen_changed=False)
        with patch('logic.bot.LandingMap.remark', return_value=House((580, 621), (470, 530), 82)):
            self.run_frames([0, 1, 2, 3, 4, 5], training=False, compass=[960]*6, distances=[45, 43, 39, 38, 37, 35])
        self.bot._resource_walker.tick.assert_not_called()
        self.down.assert_any_call('w')
        self.assertNotIn(call('shift'), self.down.call_args_list)

    def test_resource_transfer_still_requires_arrival_and_zoom_before_search(self):
        walker = self.bot._resource_walker = Mock(screen_changed=True, last_target={'x': 525, 'y': 512})
        walker.tick.return_value = True
        with patch('logic.bot.LandingMap.remark', return_value=None) as mark:
            self.run_frames([0, 1, 2, 3, 4], training=False, compass=[960]*3, distances=[115, 56, 51],
                            boxes=[(930, 415, 990, 595, .89, 1)])
        walker.tick.assert_called_once()
        mark.assert_called_once()
        self.assertEqual(mark.call_args.args[0].waypoint, (525, 512))
        self.bot._detections.assert_not_called()

    def test_circle_transfer_does_not_resume_old_house_or_grab_unrelated_door(self):
        circle = self.bot._circle_runner = Mock(screen_changed=True, last_waypoint=(475, 494))
        circle.tick.return_value = True
        with patch('logic.bot.LandingMap.remark') as mark:
            self.run_frames([0, 1, 2], training=False, compass=[960]*2, distances=[120, 90],
                            boxes=[(930, 415, 990, 595, .89, 1)])
        circle.tick.assert_called_once()
        mark.assert_not_called()
        self.bot._detections.assert_not_called()
        self.down.assert_any_call('w')

    def test_map_change_discards_ground_frame_and_pending_circle_blocks_new_pin(self):
        bot = self.bot
        circle = bot._circle_runner = Mock()
        def check(*args, **kwargs):
            circle.screen_changed = circle.tick.call_count == 1
            circle.outside = 1
            return False
        circle.tick.side_effect = check
        bot._resource_walker = Mock(screen_changed=False)
        bot._damage_runner = Mock(discard_frame=False)
        bot._damage_runner.tick.return_value = False
        self.run_frames([0, .1], training=False, compass=[960])
        bot._resource_walker.tick.assert_not_called()
        bot._damage_runner.tick.assert_called_once()
        self.assertEqual(bot.find_target_on_compass.call_count, 1)

    def test_inventory_change_discards_old_frame_even_when_no_resource_selected(self):
        bot = self.bot
        bot._resource_walker = Mock(screen_changed=True)
        bot._resource_walker.tick.return_value = False
        bot._damage_runner = Mock()
        self.run_frames([0], training=False)
        bot._resource_walker.tick.assert_called_once()
        bot._damage_runner.tick.assert_not_called()
        bot.find_target_on_compass.assert_not_called()

    def test_training_ignores_previous_jump(self):
        self.bot.initial_target_coords = (500, 500)
        with patch('logic.bot.LandingMap.remark') as mark:
            self.run_frames([0, .1], training=True, compass=[960, 960])
        mark.assert_not_called()

    def test_real_match_falls_back_to_marker(self):
        self.run_frames([0, .1], training=False, compass=[960]*2)
        self.assertEqual(self.bot.get_radar_distance.call_count, 2)
        self.down.assert_any_call('w')

    def run_door(self, prompts, times):
        self.bot.solo_enabled = True
        self.bot.observe_enabled = False
        self.bot.observer = Mock()
        self.bot.observer.stop.is_set.return_value = False
        with patch('logic.bot.DoorPrompt.read', side_effect=prompts), \
                patch('logic.bot.SoloPlay.loot') as loot:
            self.run_frames(times, training=False)
        return loot

    def solo_route(self):
        bot = self.bot
        bot.initial_target_coords = (440, 510)
        bot.solo_enabled, bot.observe_enabled = True, False
        bot.observer = Mock()
        bot.observer.stop.is_set.return_value = False
        bot.observer.detect.return_value = []
        bot.human_key_tap = Mock(return_value=(True, True))
        self.enterContext(patch('logic.solo.cursor_visible', return_value=False))

    def test_damage_breaks_standstill_without_target_and_releases_strafe(self):
        self.solo_route()
        hit = np.zeros((1080, 1920, 3), np.uint8)
        hit[1030:1050, 754:952] = (170, 228, 249)
        hit[1030:1050, 952:990] = (4, 0, 233)
        with patch('logic.bot.LandingMap.remark') as mark:
            self.run_frames([0, .1, .25, .5, .8, 1., 1.2, 1.4], training=False, images=iter([hit]*8))
        self.down.assert_any_call('w')
        self.assertEqual(sum(c.args[0] in ('a', 'd') for c in self.down.call_args_list), 1)
        self.up.assert_any_call('w', _pause=False)
        mark.assert_not_called()

    def test_damage_during_map_uses_next_ground_frame_not_old_pin_or_retry(self):
        self.solo_route()
        routes = []
        def interrupt(flow, route):
            routes.append(route)
            flow.interrupted = True
        with patch('logic.bot.LandingMap.remark', autospec=True, side_effect=interrupt):
            self.run_frames([0, .3, .65, .75, .85, .95, 1.1, 1.3], training=False,
                            compass=[960]*8, distances=[25]*8)
        self.assertEqual(len(routes), 1)
        self.assertEqual(routes[0].remaining, 3)
        self.down.assert_any_call('d')
        self.up.assert_any_call('d', _pause=False)

    def test_solo_landing_failed_overview_rechecks_once_without_following_old_pin(self):
        self.solo_route()
        def fail(route):
            route.overview_failed = True
        with patch('logic.bot.LandingMap.remark', side_effect=fail) as mark:
            times = [0, .3, .65, .75, .85, 4, 4.1, 7.2, 7.3, 10.4, 10.5, 14, 14.1]
            self.run_frames(times, training=False, compass=[960]*len(times), distances=[25]*len(times))
        self.assertEqual(mark.call_count, 4)
        self.down.assert_not_called()

    def test_solo_overview_exhausted_confirms_visible_door_without_reusing_pin(self):
        self.solo_route()
        door = [(890, 285, 1030, 735, .92, 1)]
        self.bot._radar_offset = Mock(return_value=(9, 0))
        def fail(route):
            route.overview_failed = True

        def frames():
            yield from [0, .3, .65, .75, .85, 4, 4.1, 7.2, 7.3, 10.4, 10.5]
            self.down.assert_not_called()
            self.bot._detections.return_value = door
            yield 10.6
            self.down.assert_not_called()
            self.bot._detections.return_value = []
            yield 10.7
            self.bot._detections.return_value = door
            yield 10.8
            self.down.assert_not_called()
            yield 10.9
            self.assertTrue(self.bot._ground_keys['w'])
            self.assertTrue(self.bot._ground_keys['ctrl'])
            self.bot._detections.return_value = []
            yield 11.
            self.assertFalse(any(self.bot._ground_keys.values()))
            self.bot._radar_offset.assert_not_called()
            yield from [35., 35.1, 40., 45.]
            self.assertFalse(any(self.bot._ground_keys.values()))

        with patch('logic.bot.LandingMap.remark', side_effect=fail) as mark, \
                patch('logic.bot.facade', return_value=None):
            self.run_frames(frames(), training=False, compass=[960]*22, distances=[25]*22)
        self.assertEqual(mark.call_count, 5)  # 视觉找门结束后只再做一次地图复核。
        self.assertNotIn(call('shift'), self.down.call_args_list)

    def test_landing_walks_clear_lanes_until_door_and_rechecks_map_once(self):
        self.solo_route()
        def fail(route):
            self.assertFalse(any(self.bot._ground_keys.values()))
            route.overview_failed = True

        def frames():
            yield from [0, .3, .65, .75, .85, 4, 4.1, 7.2, 7.3, 10.4, 10.5]
            self.down.assert_not_called()
            yield 10.6
            self.down.assert_not_called()  # 不能按单帧判断走动。
            yield 10.7
            self.assertTrue(self.bot._ground_keys['w'] and self.bot._ground_keys['a'])
            lane.return_value = None
            yield 10.8
            self.assertFalse(any(self.bot._ground_keys.values()))
            lane.return_value = 'd'
            yield 10.9
            self.assertFalse(any(self.bot._ground_keys.values()))
            yield 11.
            self.assertTrue(self.bot._ground_keys['w'] and self.bot._ground_keys['d'])
            yield from [11 + n * .2 for n in range(1, 61)]
            self.assertEqual(mark.call_count, 5)
            self.assertTrue(self.bot._ground_keys['w'] and self.bot._ground_keys['d'])
            self.bot._detections.return_value = [(890, 285, 1030, 735, .92, 1)]
            yield 23.1
            self.assertFalse(any(self.bot._ground_keys.values()))
            yield 23.2
            self.assertTrue(self.bot._ground_keys['ctrl'] and self.bot._ground_keys['w'])
            self.assertFalse(self.bot._ground_keys['d'])

        with patch('logic.bot.LandingMap.remark', side_effect=fail) as mark, \
                patch('logic.bot.open_landing_lane', return_value='a') as lane, \
                patch('logic.bot.facade', return_value=None):
            self.run_frames(frames(), training=False, compass=[960]*90, distances=[25]*90)
        self.assertNotIn(call('shift'), self.down.call_args_list)
        self.up.assert_any_call('w', _pause=False)

    def test_landing_walk_reconfirms_after_menu_and_stops_on_indoor_frame(self):
        self.solo_route()
        def fail(route):
            route.overview_failed = True

        def frames():
            yield from [0, .3, .65, .75, .85, 4, 4.1, 7.2, 7.3, 10.4, 10.5, 10.6, 10.7]
            self.assertTrue(self.bot._ground_keys['w'])
            with patch('logic.bot.cursor_visible', return_value=True):
                yield 10.8
                self.assertFalse(any(self.bot._ground_keys.values()))
            yield 10.9
            self.assertFalse(any(self.bot._ground_keys.values()))
            yield 11.
            self.assertTrue(self.bot._ground_keys['w'])
            self.bot._pause_generation = 1
            yield 11.1
            self.assertFalse(any(self.bot._ground_keys.values()))
            yield 11.2
            self.assertFalse(any(self.bot._ground_keys.values()))
            yield 11.3
            self.assertTrue(self.bot._ground_keys['w'])
            inside.return_value = True
            yield 11.4
            self.assertFalse(any(self.bot._ground_keys.values()))

        with patch('logic.bot.LandingMap.remark', side_effect=fail), \
                patch('logic.bot.open_landing_lane', return_value='w'), \
                patch('logic.bot.indoors', return_value=False) as inside, \
                patch('logic.bot.facade', return_value=None):
            self.run_frames(frames(), training=False, compass=[960]*20, distances=[25]*20)

    def test_no_warehouse_search_without_outdoor_transition(self):
        self.solo_route()
        dim = np.full((1080, 1920, 3), 62, np.uint8)
        dim[740:962, 360:730] = 48
        with patch('logic.bot.combat_state', return_value='hands'), \
                patch('core.buildings.indoors', return_value=True), \
                patch('logic.bot.SoloPlay.loot') as loot:
            self.run_frames([0, .1, .2, .3, .4, .5], training=False, images=iter([dim]*6))
        loot.assert_not_called()

    def test_evade_drops_held_key_and_pending_hit_on_pause(self):
        self.solo_route()
        hit = np.zeros((1080, 1920, 3), np.uint8)
        hit[1030:1050, 754:1024] = 240
        hit[1030:1050, 1024:1090] = (4, 0, 233)
        def images():
            yield hit
            self.bot._pause_generation += 1
            yield hit
            yield np.zeros_like(hit)
        self.bot._pause_generation = 0
        self.run_frames([0, .1, .2], training=False, images=images())
        self.assertEqual(self.down.call_args_list.count(call('d')), 1)
        self.assertNotIn(call('a'), self.down.call_args_list)
        self.up.assert_any_call('d', _pause=False)

    def test_damage_freshness_and_menu_interrupt_bounded_move(self):
        from core.ground import DamageDodge
        dodge = DamageDodge()
        blank = np.zeros((1080, 1920, 3), np.uint8)
        dodge.map_hit(100.)
        self.assertIsNone(dodge.update(blank, 100.1, menu=True, fresh=True))
        self.assertIsNone(dodge.update(blank, 100.2, menu=False, fresh=False))
        self.assertIsNone(dodge.update(blank, 100.8, menu=False, fresh=True))
        dodge.map_hit(101.)
        self.assertEqual(dodge.update(blank, 101.1, menu=False, fresh=True), 'start')
        self.assertEqual(dodge.update(blank, 101.2, menu=True, fresh=True), 'stop')
        self.assertIsNone(dodge.update(blank, 101.3, menu=False, fresh=True))

    def test_damage_rejects_solid_red_and_user_menu(self):
        from core.ground import damage_flash
        self.solo_route()
        hit = np.zeros((1080, 1920, 3), np.uint8)
        hit[:, :] = (4, 0, 233)
        self.assertFalse(damage_flash(hit))
        hit[1030:1050, 754:952] = 240
        self.assertFalse(damage_flash(hit))
        hit[:1030] = hit[1050:] = 0
        self.assertTrue(damage_flash(hit))
        self.run_frames([0, .1], training=False, cursor=True, images=iter([hit]*2))
        self.down.assert_not_called()
        self.bot.human_key_tap.assert_not_called()

    def test_manual_gun_reload_without_target_before_route_and_observer(self):
        self.solo_route()
        with patch('logic.bot.combat_state', return_value='reload'):
            self.run_frames([0, .1, .2, .3], training=False)
        self.bot.human_key_tap.assert_called_once_with('r')

    def test_open_warehouse_requires_floor_transition_and_repeated_indoor_hud(self):
        self.solo_route()
        bright = np.full((1080, 1920, 3), 150, np.uint8)
        dim = bright.copy()
        dim[740:962, 360:1290] = 62
        dim[740:962, 360:730] = 48
        frames = [bright, bright, dim, bright, dim, dim, dim, dim, dim, dim, dim]
        with patch('logic.bot.combat_state', return_value='hands'), \
                patch('core.buildings.indoors', return_value=True), \
                patch('logic.bot.SoloPlay.loot') as loot:
            self.run_frames([i*.15 for i in range(len(frames))], training=False, images=iter(frames))
        loot.assert_called_once_with(room_search=True)
        self.bot.human_key_tap.assert_not_called()

    def test_formal_outdoors_never_checks_inventory_even_after_training_deadlines(self):
        with patch('logic.bot.indoors', return_value=False):
            loot = self.run_door([None]*7, [0, .5, 2.2, 4, 18, 34, 50])
        loot.assert_not_called()
        self.bot._interaction_score.assert_not_called()
        self.assertNotIn(call('tab', _pause=False), self.down.call_args_list)

    def test_formal_room_searches_once_after_crossing_without_timed_rechecks(self):
        with patch('core.buildings.indoors', return_value=True), patch('logic.solo.cursor_visible', return_value=False), \
                patch('logic.bot.DoorEntry._sides', side_effect=[(np.eye(50, dtype=np.uint8)*255,)*2, (np.fliplr(np.eye(50, dtype=np.uint8))*255,)*2]):
            loot = self.run_door(['push', 'push', 'close', 'close', None],
                                 [0, .1, .55, 1.5, 1.6, 1.9, 2, 2.1, 5, 18, 35, 40])
        self.assertEqual(self.down.call_args_list, [call('f', _pause=False), call('w')])
        self.up.assert_any_call('w', _pause=False)
        loot.assert_called_once_with(room_search=True)
        self.bot.find_target_on_compass.assert_not_called()

    def test_empty_entry_rechecks_after_moving_then_retraces_verified_open_door(self):
        from core.inventory import Inventory
        bot = self.bot
        bot.solo_enabled, bot.observe_enabled = True, False
        bot.observer = Mock()
        bot.observer.stop.is_set.return_value = False
        outside, entry, boxes, side = np.random.default_rng(27).integers(0, 255, (4, 135, 240, 3), np.uint8)
        walker = bot._resource_walker = Mock(screen_changed=False)
        walker.tick.return_value = False
        armed = Inventory(('1', 'M416'), ())
        def search(**kwargs):
            self.assertFalse(any(bot._ground_keys.values()))
            return armed if kwargs.get('keep_hands') else Inventory(None, ())
        # 进入、门口搜包、向前换位、复搜、退回；到期后侧看见门提示，再对准入室视角。
        times = [0, .1, .55, 1.5, 1.6, 1.9, 2, 2.4, 3, 3.1, 4, 5, 48, 49, 49.1, 49.3, 49.4, 49.7, 51, 51.2]
        frames = [outside]*3 + [entry]*4 + [boxes]*4 + [entry]*4 + [side]*2 + [entry]*2 + [outside]
        prompts = ['push', 'push', 'close', 'close', None, None, 'close', 'close', None, None, None]
        with patch('core.buildings.indoors', side_effect=lambda frame: frame is not outside), \
                patch('logic.bot.DoorPrompt.read', side_effect=prompts), \
                patch('logic.bot.SoloPlay.loot', side_effect=search) as loot:
            self.run_frames(times, training=False, images=iter(frames))
        self.assertEqual(loot.call_args_list, [call(room_search=True), call(room_search=True, keep_hands=True)])
        self.assertEqual(self.down.call_args_list, [call('f', _pause=False), call('w'), call('w'), call('s'), call('s')])
        self.assertEqual([c.args[0] for c in bot.rotate_mouse_raw.call_args_list], [650, -650])
        walker.record_inventory.assert_called_once_with(armed)

    def test_lost_frame_during_room_probe_releases_keys_and_does_not_reopen(self):
        from core.inventory import Inventory
        bot = self.bot
        bot.solo_enabled, bot.observe_enabled = True, False
        bot.observer = Mock()
        bot.observer.stop.is_set.return_value = False
        outside, entry = np.random.default_rng(17).integers(0, 255, (2, 135, 240, 3), np.uint8)
        frames = [outside]*3 + [entry]*4 + [None, entry, entry]
        with patch('core.buildings.indoors', return_value=True), \
                patch('logic.bot.DoorPrompt.read', side_effect=['push', 'push', 'close', 'close', None]), \
                patch('logic.bot.SoloPlay.loot', return_value=Inventory(None, ())) as loot:
            self.run_frames([0, .1, .55, 1.5, 1.6, 1.9, 2, 2.4, 3, 5], training=False, images=iter(frames))
        loot.assert_called_once_with(room_search=True)
        self.assertEqual(self.down.call_args_list.count(call('w')), 2)
        self.assertEqual(self.up.call_args_list.count(call('w', _pause=False)), 2)

    def test_stop_then_close_once_before_room_search(self):
        sides = np.eye(50, dtype=np.uint8)*255
        with patch('core.buildings.indoors', return_value=True), \
                patch('logic.bot.DoorEntry._sides', side_effect=[(sides,)*2, (np.fliplr(sides),)*2]):
            loot = self.run_door(['push', 'push', 'close', 'close', 'close', 'close', 'push'],
                                 [0, .1, .55, 1.5, 1.6, 1.7, 2, 2.2, 2.5, 5])
        self.assertEqual(self.down.call_args_list, [call('f', _pause=False), call('w'), call('f', _pause=False)])
        loot.assert_called_once_with(room_search=True)

    def test_formal_search_resets_on_next_entry_and_passes_result_to_resource_walker(self):
        from core.inventory import Inventory
        bot = self.bot
        bot.solo_enabled, bot.observe_enabled = True, False
        bot.observer = Mock()
        bot.observer.stop.is_set.return_value = False
        walker = bot._resource_walker = Mock(screen_changed=False)
        walker.tick.return_value = False
        empty = Inventory(None, ())
        with patch('logic.bot.indoors', return_value=True), patch('logic.bot.DoorPrompt.read', return_value=None), \
                patch('logic.bot.DoorEntry') as entry, patch('logic.bot.ShelterExit') as leave, \
                patch('logic.bot.SoloPlay.loot', side_effect=[empty, None]) as loot:
            entry.return_value.update.return_value = 'inside'
            leave.return_value.update.return_value = 'outside'
            self.run_frames([0, .1, .2, 2, 19, 46, 47, 52, 53, 54, 55, 56], training=False)
        self.assertEqual(loot.call_args_list, [call(room_search=True)] * 2)
        walker.record_inventory.assert_called_once_with(empty)

    def test_training_room_closes_bag_and_keeps_armed_watch_without_walking(self):
        bot = self.bot
        bot.solo_enabled, bot.observe_enabled = True, False
        bot.observer = Mock()
        bot.observer.stop.is_set.return_value = False
        bot.observer.detect.return_value = []
        observer = bot.observer
        def equip(play, *, check_only):
            self.assertFalse(check_only)
            play.weapon = ('2', 'AKM')
        with patch('logic.bot.indoors', return_value=True), patch('core.buildings.indoors', return_value=True), \
                patch('logic.solo.cursor_visible', return_value=False), patch('logic.bot.DoorPrompt.read', return_value=None), \
                patch('logic.bot.SoloPlay.loot', autospec=True, side_effect=equip) as loot:
            self.run_frames([0, .1, .55, 1.5, 1.6, 2, 8, 20])
        loot.assert_called_once()
        self.assertTrue(observer.detect.called)
        bot.find_target_on_compass.assert_not_called()
        self.down.assert_not_called()

    def test_confirmed_room_starts_verified_exit_after_stay_timeout(self):
        with patch('core.buildings.indoors', return_value=True), \
                patch('logic.solo.cursor_visible', return_value=False), \
                patch('logic.bot.DoorEntry._sides', side_effect=[(np.eye(50, dtype=np.uint8)*255,)*2, (np.fliplr(np.eye(50, dtype=np.uint8))*255,)*2]), \
                patch('logic.bot.ShelterExit') as exit_cls:
            self.run_door(['push', 'push', 'close', 'close', None],
                          [0, .1, .55, 1.5, 1.6, 1.9, 2, 2.1, 20, 48, 60])
        exit_cls.assert_called_once()

    def test_confirmed_room_waits_for_circle_not_resource_or_motion(self):
        bot = self.bot
        bot.strategy = Mock(circle_loop=True, circle_entry_mode='持续进圈')
        bot._circle_runner = Mock(screen_changed=False)
        bot._circle_runner.tick.return_value = False
        bot._resource_walker = Mock(screen_changed=False)
        bot._resource_walker.tick.return_value = False
        with patch('logic.bot.indoors', return_value=True), patch('core.buildings.indoors', return_value=True), \
                patch('logic.solo.cursor_visible', return_value=False):
            self.run_door([None, None], [0, .1, .55, 1.5, 1.6, 2, 8, 20, 60])
        self.assertTrue(bot._circle_runner.tick.call_args.kwargs['shelter'])
        self.assertEqual(bot._resource_walker.tick.call_count, 1)
        bot.rotate_mouse_raw.assert_not_called()

    def test_walking_stall_backs_up_and_resumes_same_house_without_remarking(self):
        from core.landing_map import House, HouseRoute
        route = self.bot._training_route = HouseRoute()
        route.marked(House((582, 600), (680, 615)), 10.)
        self.bot.prepare_training_map = Mock(return_value=False)
        with patch('core.ground.detour_side', return_value='a'):
            self.run_frames([0, 1, 9, 10, 11, 12, 13, 14, 15], compass=[960]*9, distances=[39]*9)
        self.assertEqual(self.down.call_args_list[:4], [call('w'), call('s'), call('a'), call('w')])
        self.assertNotIn(call('shift'), self.down.call_args_list)
        self.assertNotIn(call('space', _pause=False), self.down.call_args_list)
        self.bot.prepare_training_map.assert_not_called()
        self.assertTrue(route.active)

    def test_marker_loss_interrupts_backing_before_a_vault_or_detour(self):
        from core.landing_map import House, HouseRoute
        route = self.bot._training_route = HouseRoute()
        route.marked(House((582, 600), (680, 615)), 10.)
        def frames():
            yield from (0, 1, 9, 10)
            self.assertTrue(self.bot._ground_keys['s'])
            yield 10.1
            self.assertFalse(any(self.bot._ground_keys.values()))
        self.run_frames(frames(), compass=[960]*4 + [None], distances=[39]*5)
        self.assertEqual(self.down.call_args_list, [call('w'), call('s')])
        self.assertTrue(route.active)

    def test_low_obstacle_releases_back_before_forward_and_space(self):
        def frames():
            yield 0
            yield .1
            self.assertTrue(self.bot._ground_keys['s'])
            self.assertFalse(self.bot._ground_keys['w'])
            yield 1.1
            self.assertFalse(self.bot._ground_keys['s'])
            self.assertTrue(self.bot._ground_keys['w'])
        with patch('logic.bot.LocalRoute.update', side_effect=[None, 'back', 'vault']):
            self.run_frames(frames(), training=False, compass=[960]*3)
        self.assertEqual(self.down.call_args_list.count(call('space', _pause=False)), 1)
        self.up.assert_any_call('space', _pause=False)

    def test_already_facing_open_door_does_not_walk_out(self):
        loot = self.run_door(['close', 'close', 'push', None, None, None], [0, .1, .4, .6, .8, 1.1])
        self.down.assert_not_called()
        loot.assert_not_called()

    def test_close_prompt_disappears_no_blind_key(self):
        loot = self.run_door(['close', None], [0, .1])
        self.down.assert_not_called()
        loot.assert_not_called()

    def test_push_rechecked_and_uses_interact_key(self):
        with patch('logic.bot.DoorPrompt.read', side_effect=['push', 'push']):
            self.run_frames([0, .1])
        self.down.assert_called_once_with('f', _pause=False)
        self.up.assert_called_once_with('f', _pause=False)

    def test_pause_during_reaction_invalidates_push_confirmation(self):
        def resume():
            self.bot._pause_generation = 1
        with patch('logic.bot.DoorPrompt.read', return_value='push'), \
                patch.object(self.bot, '_human_react', side_effect=resume):
            self.run_frames([0, .1])
        self.down.assert_not_called()

    def test_door_verification_does_not_wait_for_observer(self):
        self.bot.solo_enabled = True
        self.bot.observer = None
        with patch('logic.bot.DoorPrompt.read', return_value='push'):
            self.run_frames([0, .1], training=False)
        self.down.assert_called_once_with('f', _pause=False)

    def test_push_disappears_or_becomes_close_does_not_interact(self):
        with patch('logic.bot.DoorPrompt.read', side_effect=['push', 'close', 'push', None]):
            self.run_frames([0, .1, .2, .3])
        self.down.assert_not_called()

    def test_door_takes_priority_over_looting_and_aim(self):
        self.bot.solo_enabled = True
        self.bot.observer = Mock()
        self.bot.observer.stop.is_set.return_value = False
        with patch('logic.bot.DoorPrompt.read', side_effect=['push', 'push']), \
                patch('logic.bot.SoloPlay.loot') as loot:
            self.run_frames([0, .1])
        self.down.assert_called_once_with('f', _pause=False)
        loot.assert_not_called()

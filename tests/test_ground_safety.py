"""Offline safety checks: no real keyboard, mouse, game window or hooks."""
import threading
import unittest
from unittest.mock import Mock, patch, call

import numpy as np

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
        self.down = self.enterContext(patch('logic.bot.pydirectinput.keyDown', return_value=True))
        self.up = self.enterContext(patch('logic.bot.pydirectinput.keyUp', return_value=True))
        self.press = self.enterContext(patch('logic.bot.pydirectinput.press'))
        self.event = self.enterContext(patch('logic.bot.win32api.keybd_event'))
        self.mouse = self.enterContext(patch('logic.bot.win32api.mouse_event'))
        self.focus = self.enterContext(patch('logic.bot.win32gui.SetForegroundWindow'))
        self.enterContext(patch('logic.bot.win32api.SetCursorPos'))
        self.enterContext(patch('builtins.print'))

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
        self.bot.keybinds = {}
        self.bot.bind_key = lambda key: key
        self.bot._key_down = Mock(side_effect=[False, True, False, False])
        with patch('logic.bot.ctypes.windll.user32.MapVirtualKeyW', return_value=1):
            self.bot.check_landing_bag()
        self.assertTrue(self.bot._landing_map_open)
        self.bot.human_click = Mock()
        self.bot._ground_input_allowed = Mock(return_value=True)
        self.bot._landing_tick(100)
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

    def run_frames(self, times, *, training=True, boxes=(), compass=None, cursor=False, distances=None):
        bot = self.bot
        bot.yolo_model = Mock()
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
            return frame, {}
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

    def test_failed_remark_does_not_follow_visible_old_pin(self):
        self.bot.initial_target_coords = (500, 500)
        with patch('logic.bot.LandingMap.remark', return_value=None) as mark:
            self.run_frames([0, 1, 2, 3, 4, 7, 8, 12, 13, 16], training=False, compass=[960]*10, distances=[30]*10)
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

    def test_training_coarse_arrival_does_not_reopen_map(self):
        from core.landing_map import House, HouseRoute
        route = self.bot._training_route = HouseRoute(coarse=True)
        route.marked(House((600, 600), (665, 654)), 10.)
        self.bot.prepare_training_map = Mock(return_value=False)
        self.run_frames([0, 1, 2, 3, 4], training=True, compass=[960]*5, distances=[120, 56, 53, 50, 42],
                        boxes=[(872, 560, 1015, 695, .804, 0)])
        self.bot.prepare_training_map.assert_not_called()
        self.assertTrue(route.coarse)
        self.assertEqual(route.remaining, 0)
        self.assertIsNone(self.bot._training_route)
        self.down.assert_any_call('w')
        self.up.assert_any_call('w', _pause=False)

    def test_training_lost_pin_falls_back_without_reopening_map(self):
        from core.landing_map import House, HouseRoute
        route = self.bot._training_route = HouseRoute()
        route.marked(House((600, 600), (665, 654)), 10.)
        self.bot.prepare_training_map = Mock(return_value=False)
        with patch('logic.bot.LandingMap.remark') as formal:
            self.run_frames([0, 7.1, 8.2, 8.3], training=True)
        self.bot.prepare_training_map.assert_not_called()
        self.assertEqual(route.excluded, [(665, 654)])
        self.assertEqual(route.remaining, 0)
        self.assertIsNone(self.bot._training_route)
        formal.assert_not_called()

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

    def test_enter_and_keep_bag_without_close_key(self):
        with patch('core.buildings.indoors', return_value=True), patch('logic.solo.cursor_visible', return_value=False), \
                patch('logic.bot.DoorEntry._sides', side_effect=[(np.eye(50, dtype=np.uint8)*255,)*2, (np.fliplr(np.eye(50, dtype=np.uint8))*255,)*2]):
            loot = self.run_door(['push', 'push', 'close', 'close', None], [0, .1, .55, 1.5, 1.6, 1.9, 2, 2.1])
        self.assertEqual(self.down.call_args_list, [call('f', _pause=False), call('w'), call('tab', _pause=False)])
        self.up.assert_any_call('w', _pause=False)
        loot.assert_not_called()
        self.bot.find_target_on_compass.assert_not_called()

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

    def test_stuck_uses_configured_jump_vault_before_detouring(self):
        self.bot.keybinds = {'jump': 'j'}
        with patch('logic.bot.LocalRoute.update', side_effect=[None, 'vault', None]):
            self.run_frames([0, .1, .2], training=False, compass=[960, 960])
        self.down.assert_any_call('j', _pause=False)
        self.up.assert_any_call('j', _pause=False)

    def test_already_facing_open_door_does_not_walk_out(self):
        loot = self.run_door(['close', 'close', 'push', None, None, None], [0, .1, .4, .6, .8, 1.1])
        self.down.assert_not_called()
        loot.assert_not_called()

    def test_close_prompt_disappears_no_blind_key(self):
        loot = self.run_door(['close', None], [0, .1])
        self.down.assert_not_called()
        loot.assert_not_called()

    def test_push_rechecked_and_uses_interact_key(self):
        self.bot.keybinds = {'interact': 'g'}
        with patch('logic.bot.DoorPrompt.read', side_effect=['push', 'push']):
            self.run_frames([0, .1])
        self.down.assert_called_once_with('g', _pause=False)
        self.up.assert_called_once_with('g', _pause=False)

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

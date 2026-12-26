# -*- coding: utf-8 -*-
"""资源点连走/补点流程回归（离屏 mock，不启动游戏）。"""
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from core.inventory import Inventory, Item
from core.resource_walker import ResourceWalker
from core.strategy import StrategySettings


def map_frame(player=(964, 540)):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    cv2.circle(frame, player, 7, (0, 230, 230), -1)
    return frame


class ResourceWalkerTests(unittest.TestCase):
    def make_bot(self, *, empty_only=False, points=None):
        bot = Mock()
        bot.strategy = StrategySettings(resource_walk=True, empty_inventory_fallback=empty_only,
                                        force_resource_fallback=not empty_only)
        bot.running = True
        bot.check_interrupt.return_value = False
        bot._wait_while_running.return_value = True
        bot._ground_input_allowed.return_value = True
        bot.find_image.return_value = (True, 0.99, (10, 10))
        bot.image_dir = 'image'
        info = {'screen_pos': (0, 0), 'border': (0, 0), 'real_client_size': (1920, 1080),
                'map_offset': (420, 0)}
        bot.capture_game_screen.return_value = (map_frame(), info)
        bot.virtual_to_real_screen.side_effect = lambda vx, vy, i: (int(vx), int(vy))
        bot.target_points = points if points is not None else [
            {'id': 1, 'name': 'A', 'x': 100, 'y': 100},
            {'id': 2, 'name': 'B', 'x': 500, 'y': 500},
            {'id': 3, 'name': 'C', 'x': 900, 'y': 900},
        ]
        return bot

    def test_solo_hit_on_map_closes_and_defers_movement_to_ground(self):
        bot = self.make_bot()
        runner = ResourceWalker(bot, interval=0, run_seconds=0)
        bot.solo_enabled = True
        frame, _ = bot.capture_game_screen.return_value
        frame[1030:1050, 754:1024] = 240
        frame[1030:1050, 1024:1090] = (4, 0, 233)
        bot._ground_keys = {'w': True, 'a': True}
        bot._human_key_hold.side_effect = lambda *args: bot.ensure_keys_released.assert_called_once()
        self.assertFalse(runner.tick(100.))
        self.assertTrue(runner.hit_on_map)
        self.assertEqual(bot._human_key_hold.call_count, 2)
        bot._map_right_click.assert_not_called()
        bot.compass_align.assert_not_called()

    def test_off_mode_does_nothing(self):
        bot = self.make_bot()
        bot.strategy = StrategySettings(resource_walk=True, empty_inventory_fallback=False,
                                        force_resource_fallback=False)
        walker = ResourceWalker(bot, interval=0)
        self.assertFalse(walker.tick(10.0))
        bot.capture_game_screen.assert_not_called()

    def test_walk_disabled_does_nothing(self):
        bot = self.make_bot()
        bot.strategy = StrategySettings(resource_walk=False, force_resource_fallback=True)
        walker = ResourceWalker(bot, interval=0)
        self.assertFalse(walker.tick(10.0))
        bot.capture_game_screen.assert_not_called()

    def test_force_next_marks_nearest_point_and_resets(self):
        bot = self.make_bot()
        walker = ResourceWalker(bot, interval=0, run_seconds=0)
        with patch('core.resource_walker.time.sleep'), patch('core.resource_walker.time.monotonic', return_value=50.0):
            self.assertTrue(walker.tick(50.0))
        # 玩家在虚拟 (964,540) -> 地图坐标 (544,540)；最近点是 B(500,500)
        self.assertEqual(walker.last_target['id'], 2)
        self.assertTrue(walker.screen_changed)
        bot.human_key_tap.assert_not_called()
        # 点位地图坐标 + map_offset(420,0) -> 虚拟客户区 (920, 500)
        bot.virtual_to_real_screen.assert_any_call(920, 500, unittest.mock.ANY)
        bot._map_right_click.assert_called_with(920, 500)
        bot.compass_align.assert_called_once()
        self.assertEqual(walker.executed, {2})

    def test_second_tick_picks_remaining_point(self):
        bot = self.make_bot()
        walker = ResourceWalker(bot, interval=0, run_seconds=0)
        with patch('core.resource_walker.time.sleep'), patch('core.resource_walker.time.monotonic', return_value=50.0):
            walker.tick(50.0)
            walker.tick(50.0)
        self.assertEqual(walker.executed, {2, 3})

    def test_all_points_done_returns_false(self):
        bot = self.make_bot()
        walker = ResourceWalker(bot, interval=0, run_seconds=0)
        walker.executed = {1, 2, 3}
        with patch('core.resource_walker.time.sleep'), patch('core.resource_walker.time.monotonic', return_value=50.0):
            self.assertFalse(walker.tick(50.0))

        bot._human_key_hold.assert_not_called()

    def test_landing_point_excluded_and_map_opened_only_once(self):
        bot = self.make_bot()
        walker = ResourceWalker(bot, interval=0, run_seconds=0)
        walker.mark_executed(2)
        self.assertTrue(walker.tick())
        self.assertEqual(walker.executed, {2, 3})
        self.assertEqual(bot._human_key_hold.call_count, 2)  # 一开一关
        bot.capture_game_screen.assert_called_once()

    def test_no_position_does_not_choose_a_point_near_origin(self):
        bot = self.make_bot()
        walker = ResourceWalker(bot, interval=0, run_seconds=0)
        with patch('core.resource_walker.find_player_centroid', return_value=None):
            self.assertFalse(walker.tick())
        self.assertEqual(bot._human_key_hold.call_count, 2)
        bot._map_right_click.assert_not_called()
        self.assertFalse(walker.executed)

    def test_failed_mark_or_alignment_does_not_run_or_consume_point(self):
        for failure in ('coords', 'click', 'compass'):
            with self.subTest(failure=failure):
                bot = self.make_bot()
                if failure == 'coords':
                    bot.virtual_to_real_screen.side_effect = lambda *args: (None, None)
                elif failure == 'click':
                    bot._map_right_click.return_value = False
                else:
                    bot.compass_align.return_value = False
                walker = ResourceWalker(bot, interval=0, run_seconds=0)
                self.assertFalse(walker.tick())
                bot._set_ground_key.assert_not_called()
                self.assertFalse(walker.executed)

    def test_interrupted_run_releases_movement_without_consuming_point(self):
        bot = self.make_bot()
        def interrupt(key, state):
            if key == 'w' and state:
                bot.check_interrupt.return_value = True
        bot._set_ground_key.side_effect = interrupt
        walker = ResourceWalker(bot, interval=0)
        self.assertFalse(walker.tick())
        bot._set_ground_key.assert_any_call('w', False)
        bot._set_ground_key.assert_any_call('shift', False)
        self.assertFalse(walker.executed)

    def test_empty_only_does_not_poll_or_open_backpack_without_room_result(self):
        bot = self.make_bot(empty_only=True)
        walker = ResourceWalker(bot, interval=3, run_seconds=0)
        for now in (50., 60., 600.):
            self.assertFalse(walker.tick(now))
            self.assertFalse(walker.screen_changed)
        self.assertEqual(walker.next_check, 0.)
        bot.human_key_tap.assert_not_called()
        bot._human_key_hold.assert_not_called()
        bot.capture_game_screen.assert_not_called()

    def test_empty_only_latest_unknown_weapon_or_nearby_item_clears_confirmation(self):
        bot = self.make_bot(empty_only=True)
        walker = ResourceWalker(bot, interval=0, run_seconds=0)
        for inv in (None, Inventory(None, (), weapon_conflict=True), Inventory(('2', 'AKM'), ()),
                    Inventory(None, (Item('5.56', 100, 150),))):
            with self.subTest(inv=inv):
                walker.record_inventory(Inventory(None, ()))
                walker.record_inventory(inv)
                self.assertFalse(walker.tick())
                self.assertFalse(walker.screen_changed)
        bot.human_key_tap.assert_not_called()
        bot._human_key_hold.assert_not_called()
        bot.capture_game_screen.assert_not_called()

    def test_empty_only_consumes_confirmation_once_after_success(self):
        bot = self.make_bot(empty_only=True)
        walker = ResourceWalker(bot, interval=0, run_seconds=0)
        walker.record_inventory(Inventory(None, ()))
        self.assertTrue(walker.tick())
        self.assertTrue(walker.screen_changed)
        bot._map_right_click.assert_called_once_with(920, 500)
        self.assertFalse(walker.tick())
        self.assertFalse(walker.screen_changed)
        bot.capture_game_screen.assert_called_once()
        walker.record_inventory(Inventory(None, ()))
        self.assertTrue(walker.tick())
        self.assertEqual(walker.executed, {2, 3})
        bot.human_key_tap.assert_not_called()

    def test_empty_only_failed_alignment_can_retry_after_cooldown(self):
        bot = self.make_bot(empty_only=True)
        bot.compass_align.side_effect = [False, True]
        walker = ResourceWalker(bot, interval=3, run_seconds=0)
        walker.record_inventory(Inventory(None, ()))
        self.assertFalse(walker.tick(50.))
        self.assertTrue(walker.screen_changed)
        self.assertGreaterEqual(walker.next_check, 53.)
        self.assertFalse(walker.tick(52.))
        self.assertFalse(walker.screen_changed)
        self.assertTrue(walker.tick(walker.next_check))
        self.assertEqual(walker.executed, {2})

    def test_reset_clears_progress_and_room_result(self):
        bot = self.make_bot(empty_only=True)
        walker = ResourceWalker(bot, interval=0, run_seconds=0)
        walker.executed = {1, 2}
        walker.record_inventory(Inventory(None, ()))
        walker.reset()
        self.assertEqual(walker.executed, set())
        self.assertFalse(walker.tick())
        self.assertFalse(walker.screen_changed)
        bot._human_key_hold.assert_not_called()


if __name__ == '__main__':
    unittest.main()

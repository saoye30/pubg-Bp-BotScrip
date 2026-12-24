# -*- coding: utf-8 -*-
"""资源点连走/补点流程回归（离屏 mock，不启动游戏）。"""
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from core.resource_walker import ResourceWalker
from core.strategy import StrategySettings


def map_frame(player=(964, 540)):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    cv2.circle(frame, player, 7, (0, 230, 230), -1)
    return frame


class ResourceWalkerTests(unittest.TestCase):
    def make_bot(self, *, empty=True, points=None):
        bot = Mock()
        bot.strategy = StrategySettings(resource_walk=True, empty_inventory_fallback=False,
                                        force_resource_fallback=True)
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
        # 点位地图坐标 + map_offset(420,0) -> 虚拟客户区 (920, 500)
        bot.virtual_to_real_screen.assert_any_call(920, 500, unittest.mock.ANY)
        bot._human_click.assert_called_with(920, 500, button='right')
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
        bot._human_click.assert_not_called()
        self.assertFalse(walker.executed)

    def test_failed_mark_or_alignment_does_not_run_or_consume_point(self):
        for failure in ('coords', 'click', 'compass'):
            with self.subTest(failure=failure):
                bot = self.make_bot()
                if failure == 'coords':
                    bot.virtual_to_real_screen.side_effect = lambda *args: (None, None)
                elif failure == 'click':
                    bot._human_click.return_value = False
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

    def test_cooldown_begins_after_slow_inventory_check(self):
        bot = self.make_bot()
        bot.strategy = StrategySettings(resource_walk=True, empty_inventory_fallback=True,
                                        force_resource_fallback=False)
        walker = ResourceWalker(bot, interval=3)
        walker.inventory_empty = Mock(return_value=False)
        with patch('core.resource_walker.time.monotonic', side_effect=[50., 57.]):
            self.assertFalse(walker.tick(50.))
            self.assertTrue(walker.screen_changed)
            self.assertEqual(walker.next_check, 60.)
            self.assertFalse(walker.tick(59.))
            self.assertFalse(walker.screen_changed)
        walker.inventory_empty.assert_called_once()

    def test_empty_only_requires_empty_inventory(self):
        bot = self.make_bot()
        bot.strategy = StrategySettings(resource_walk=True, empty_inventory_fallback=True,
                                        force_resource_fallback=False)
        walker = ResourceWalker(bot, interval=0, run_seconds=0)
        walker.inventory_empty = Mock(return_value=False)
        with patch('core.resource_walker.time.sleep'), patch('core.resource_walker.time.monotonic', return_value=50.0):
            self.assertFalse(walker.tick(50.0))
        walker.inventory_empty = Mock(return_value=None)
        with patch('core.resource_walker.time.sleep'), patch('core.resource_walker.time.monotonic', return_value=50.0):
            self.assertFalse(walker.tick(50.0))
        walker.inventory_empty = Mock(return_value=True)
        with patch('core.resource_walker.time.sleep'), patch('core.resource_walker.time.monotonic', return_value=50.0):
            self.assertTrue(walker.tick(50.0))
        bot._human_click.assert_called_with(920, 500, button='right')

    def test_reset_clears_progress(self):
        walker = ResourceWalker(Mock(), interval=0)
        walker.executed = {1, 2}
        walker.reset()
        self.assertEqual(walker.executed, set())

    def test_empty_inventory_reads_backpack_and_returns_result(self):
        bot = self.make_bot()
        walker = ResourceWalker(bot, interval=0)
        bot.human_key_tap = Mock()
        inv = Mock()
        inv.equipped = None
        inv.nearby = ()
        with patch('core.resource_walker.read_inventory', return_value=inv):
            self.assertTrue(walker.inventory_empty())
        self.assertEqual([c.args[0] for c in bot.human_key_tap.call_args_list], ['tab', 'tab'])
        with patch('core.resource_walker.read_inventory', return_value=None):
            self.assertIsNone(walker.inventory_empty())


if __name__ == '__main__':
    unittest.main()

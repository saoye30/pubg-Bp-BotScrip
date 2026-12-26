# -*- coding: utf-8 -*-
"""跑圈流程回归（离线，不启动游戏）：用合成大地图驱动 CircleRunner.tick。"""
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from core.circle_runner import CircleRunner
from core.strategy import StrategySettings


def map_frame(center=(964, 540), radius=300, player=(1400, 900)):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    cv2.circle(frame, center, radius, (235, 235, 235), 3)
    cv2.circle(frame, player, 7, (0, 230, 230), -1)
    return frame


class CircleRunnerTests(unittest.TestCase):
    def make_bot(self, frame):
        bot = Mock()
        bot.strategy = StrategySettings(circle_entry_mode='持续进圈', circle_target_mode='毒圈边')
        bot.running = True
        bot.check_interrupt.return_value = False
        bot._wait_while_running.return_value = True
        bot.find_image.return_value = (True, 0.99, (10, 10))
        info = {'screen_pos': (0, 0), 'border': (0, 0), 'real_client_size': (1920, 1080),
                'game_offset': (0, 0), 'map_offset': (424, 0)}
        bot.capture_game_screen.return_value = (frame, info)
        bot.virtual_to_real_screen.return_value = (1400, 900)
        return bot

    def test_solo_hit_on_map_closes_and_defers_movement_to_ground(self):
        bot = self.make_bot(map_frame())
        runner = CircleRunner(bot, interval=0, run_seconds=0)
        runner.outside = 1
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

    def test_player_outside_runs_and_marks_target(self):
        frame = map_frame()
        bot = self.make_bot(frame)
        runner = CircleRunner(bot, interval=0, run_seconds=0)
        with patch('core.circle_runner.time.sleep'), patch('core.circle_runner.time.monotonic', return_value=100.0):
            self.assertFalse(runner.tick(100.0))   # 第一次只是确认圈外 1/2
            self.assertTrue(runner.tick(100.0))    # 第二次确认后执行进圈
        bot._map_right_click.assert_called_with(1400, 900)
        bot._human_key_hold.assert_called_with('m', unittest.mock.ANY)
        bot.compass_align.assert_called_once()
        self.assertEqual(runner.outside, 0)

    def test_shelter_waits_then_marks_safe_house_without_running_into_door(self):
        bot = self.make_bot(map_frame())
        bot.target_points = [dict(kind='house', x=540, y=525), dict(kind='bp', x=630, y=545),
                             dict(kind='house', x=910, y=860)]
        bot.strategy = StrategySettings(circle_entry_mode='三阶段反跑')
        runner = CircleRunner(bot)
        self.assertFalse(runner.tick(100, shelter=True))
        self.assertFalse(runner.tick(103, shelter=True))
        self.assertTrue(runner.tick(109, shelter=True))
        self.assertEqual(runner.last_waypoint, (540, 525))
        bot.virtual_to_real_screen.assert_called_once_with(964., 525., bot.capture_game_screen.return_value[1])
        bot._ground_press.assert_not_called()
        bot._set_ground_key.assert_not_called()
        bot.compass_align.assert_not_called()

    def test_shelter_does_not_leave_with_ambiguous_player(self):
        frame = map_frame()
        cv2.circle(frame, (1270, 870), 9, (0, 230, 230), -1)
        bot = self.make_bot(frame)
        runner = CircleRunner(bot)
        self.assertFalse(runner.tick(50, shelter=True))
        self.assertFalse(runner.tick(65, shelter=True))
        bot._map_right_click.assert_not_called()

    def test_player_inside_waits_without_actions(self):
        frame = map_frame(player=(964, 540))
        bot = self.make_bot(frame)
        runner = CircleRunner(bot, interval=0, run_seconds=0)
        with patch('core.circle_runner.time.sleep'), patch('core.circle_runner.time.monotonic', return_value=100.0):
            self.assertFalse(runner.tick(100.0))
        bot._map_right_click.assert_not_called()
        bot.compass_align.assert_not_called()

    def test_circle_loop_disabled_skips(self):
        bot = self.make_bot(map_frame())
        bot.strategy = StrategySettings(circle_loop=False)
        runner = CircleRunner(bot, interval=0)
        self.assertFalse(runner.tick(0.0))
        bot.capture_game_screen.assert_not_called()

    def test_missing_circle_closes_map_and_waits(self):
        bot = self.make_bot(np.zeros((1080, 1920, 3), np.uint8))
        runner = CircleRunner(bot, interval=0)
        with patch('core.circle_runner.time.sleep'), patch('core.circle_runner.time.monotonic', return_value=1.0):
            self.assertFalse(runner.tick(1.0))
        bot.compass_align.assert_not_called()

    def test_slow_map_check_still_leaves_full_cooldown(self):
        bot = self.make_bot(map_frame())
        runner = CircleRunner(bot)
        with patch.object(runner, '_check_circle', return_value=False) as check, \
                patch('core.circle_runner.time.monotonic', side_effect=[100, 111]):
            self.assertFalse(runner.tick(100))
            self.assertEqual(runner.next_check, 119)
            self.assertFalse(runner.tick(118))
            check.assert_called_once_with(bot.strategy, False)

    def test_recognition_failure_closes_verified_map_and_clears_confirmation(self):
        bot = self.make_bot(map_frame())
        runner = CircleRunner(bot)
        runner.outside = 1
        with patch('core.circle_runner.map_view', side_effect=ValueError('invalid map')):
            with self.assertRaises(ValueError):
                runner.tick(100.)
        self.assertEqual(bot._human_key_hold.call_count, 2)
        self.assertEqual(runner.outside, 0)
        self.assertTrue(runner.screen_changed)
        self.assertFalse(runner.tick(101.))
        self.assertFalse(runner.screen_changed)

    def test_interval_guard(self):
        bot = self.make_bot(map_frame())
        runner = CircleRunner(bot, interval=2.0)
        runner.tick(10.0)
        bot.capture_game_screen.reset_mock()
        self.assertFalse(runner.tick(11.0))
        bot.capture_game_screen.assert_not_called()


if __name__ == '__main__':
    unittest.main()

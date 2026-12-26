# -*- coding: utf-8 -*-
"""细节设置与策略规则回归：真值表来自对原版 standard.dll 的黑盒实测。"""
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import ANY, Mock, call, patch

from core.strategy import (CIRCLE_ENTRY_MODE_TO_REVERSE_PHASES, CIRCLE_ENTRY_MODE_OPTIONS,
                           CIRCLE_TARGET_MODE_OPTIONS, PRE_START_CLICK_POINTS, StrategySettings,
                           TEAM_PLAY_MODE_OPTIONS, circle_reverse_phases, choose_next_point,
                           default_settings, is_team_mode_forced_squad, load_strategy,
                           normalize_circle_entry_mode, normalize_circle_target_mode,
                           normalize_team_play_mode, pre_start_clicks, resolve_resource_fallback_mode,
                           save_strategy, team_play_mode_locked)
from core.daily_supply import DailySupplyGate, DailySupplyRunner, CLAIM_ROI, CLOSE_ROI
from core.prestart import PreStartSetup


class CircleRuleTests(unittest.TestCase):
    def test_entry_mode_options_and_phases_match_original(self):
        self.assertEqual(CIRCLE_ENTRY_MODE_OPTIONS,
                         ('原地等死', '持续进圈', '一阶段反跑', '二阶段反跑', '三阶段反跑', '四阶段反跑', '五阶段反跑'))
        self.assertEqual(CIRCLE_ENTRY_MODE_TO_REVERSE_PHASES,
                         {'持续进圈': (0,), '一阶段反跑': (1,), '二阶段反跑': (2,), '三阶段反跑': (3,),
                          '四阶段反跑': (4,), '五阶段反跑': (5,), '原地等死': (-1,)})
        self.assertEqual(circle_reverse_phases('四阶段反跑'), (4,))
        self.assertEqual(circle_reverse_phases('原地等死'), (-1,))
        with self.assertRaises(ValueError):
            circle_reverse_phases('')

    def test_entry_mode_normalization_truth_table(self):
        cases = {'四阶段反跑': '四阶段反跑', '一阶段反跑': '一阶段反跑', '五阶段反跑': '五阶段反跑',
                 '阶段4反跑': '四阶段反跑', '第4阶段反跑': '四阶段反跑', '4阶段反跑': '四阶段反跑',
                 '持续进圈': '持续进圈', '原地等死': '原地等死',
                 '1': None, '2': None, '4': None, '一': None, '四': None, '四阶段': None,
                 '反跑4': None, '0': None, '': None, None: None, 4: None}
        for raw, expected in cases.items():
            self.assertEqual(normalize_circle_entry_mode(raw), expected, raw)

    def test_target_mode_normalization_truth_table(self):
        cases = {'毒圈边': '毒圈边', '毒圈中点': '毒圈中点', '圈边': '毒圈边', '边缘': '毒圈边',
                 '圈中心': '毒圈中点', '毒圈中心': '毒圈中点', '圆心': '毒圈中点',
                 '边': None, '中点': None, '安全区边': None, '': None, None: None}
        for raw, expected in cases.items():
            self.assertEqual(normalize_circle_target_mode(raw), expected, raw)

class FallbackRuleTests(unittest.TestCase):
    def test_empty_fallback_wins_when_both_enabled(self):
        self.assertEqual(resolve_resource_fallback_mode(False, False), 'off')
        self.assertEqual(resolve_resource_fallback_mode(True, False), 'empty_only')
        self.assertEqual(resolve_resource_fallback_mode(False, True), 'force_next')
        self.assertEqual(resolve_resource_fallback_mode(True, True), 'empty_only')

    def test_choose_next_point_respects_mode_and_inventory(self):
        points = [{'id': 1, 'x': 0, 'y': 0}, {'id': 2, 'x': 10, 'y': 0}, {'id': 3, 'x': 100, 'y': 0}]
        self.assertIsNone(choose_next_point(points, [1], (0, 0), 'off', inventory_empty=True))
        self.assertEqual(choose_next_point(points, [1], (0, 0), 'empty_only', inventory_empty=True)['id'], 2)
        self.assertIsNone(choose_next_point(points, [1], (0, 0), 'empty_only', inventory_empty=False))
        self.assertEqual(choose_next_point(points, [1], (0, 0), 'force_next', inventory_empty=False)['id'], 2)
        self.assertIsNone(choose_next_point(points, [1, 2, 3], (0, 0), 'force_next'))


class TeamRuleTests(unittest.TestCase):
    def test_forced_squad_truth_table(self):
        self.assertEqual([is_team_mode_forced_squad(n, c) for n in (False, True) for c in (False, True)],
                         [True, True, False, True])

    def test_team_lock_by_mode(self):
        self.assertFalse(team_play_mode_locked(StrategySettings()))
        self.assertTrue(team_play_mode_locked(StrategySettings(normal_mode=False, competitive_mode=True)))
        self.assertTrue(team_play_mode_locked(StrategySettings(normal_mode=False, arcade_mode=True)))

    def test_team_normalization(self):
        self.assertEqual(normalize_team_play_mode('单四'), '单四模式')
        self.assertEqual(normalize_team_play_mode(''), '单四模式')
        self.assertEqual(normalize_team_play_mode(None), '单四模式')


class PreStartClickTests(unittest.TestCase):
    def test_normal_fixed_clicks_only_select_perspective_and_team(self):
        clicks = pre_start_clicks(StrategySettings())
        self.assertEqual(clicks, [('第三人称', (153, 628)), ('单四模式', (364, 679))])
        self.assertEqual(PRE_START_CLICK_POINTS['normal_map_switch'], (387, 732))

    def test_normal_can_pick_team(self):
        clicks = pre_start_clicks(StrategySettings(team_play_mode='单双模式'))
        self.assertIn(('单双模式', (229, 680)), clicks)

    def test_competitive_clicks_first_person_and_ranked_team(self):
        clicks = pre_start_clicks(StrategySettings(normal_mode=False, competitive_mode=True, perspective='第一人称'))
        self.assertEqual(clicks, [('第一人称', (327, 680)), ('单四模式', (368, 735))])

    def test_arcade_has_no_fixed_clicks(self):
        clicks = pre_start_clicks(StrategySettings(normal_mode=False, arcade_mode=True))
        self.assertEqual(clicks, [])


class SettingsTests(unittest.TestCase):
    def test_defaults_match_screenshot(self):
        s = default_settings()
        self.assertTrue(s.normal_mode and not s.competitive_mode and not s.arcade_mode)
        self.assertEqual(s.daily_supply_time, '09:00')
        self.assertTrue(s.daily_supply and s.empty_inventory_fallback and not s.force_resource_fallback)
        self.assertEqual((s.circle_entry_mode, s.circle_target_mode), ('四阶段反跑', '毒圈边'))
        self.assertEqual(s.team_play_mode, '单四模式')

    def test_validate_rejects_bad_values(self):
        with self.assertRaises(ValueError):
            StrategySettings(normal_mode=True, competitive_mode=True).validate()
        with self.assertRaises(ValueError):
            StrategySettings(daily_supply_time='25:00').validate()
        with self.assertRaises(ValueError):
            StrategySettings(circle_entry_mode='瞎填').validate()
        with self.assertRaises(ValueError):
            StrategySettings(team_play_mode='无效').validate()
        with self.assertRaises(ValueError):
            StrategySettings(secondary_password='12 34').validate()

    def test_retired_settings_are_ignored_without_resetting_active_options(self):
        old = dict(team_mode=True, team_is_leader=True, pickup_mode='经验模式',
                   no_experience_point_action='返回大厅', region='欧服', look_at_sky='是',
                   jump_mode='high_glide', keep_items_mode='绷带和急救包')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'strategy_settings.json'
            path.write_text(json.dumps(dict(old, team_play_mode='单双模式', daily_supply_time='15:37')),
                            encoding='utf-8')
            settings = load_strategy(path)
            self.assertEqual(settings, StrategySettings(team_play_mode='单双模式', daily_supply_time='15:37'))
            self.assertIn(('单双模式', PRE_START_CLICK_POINTS['team_duo']), pre_start_clicks(settings))
            save_strategy(settings, path)
            self.assertTrue(old.keys().isdisjoint(json.loads(path.read_text(encoding='utf-8'))))

    def test_save_load_roundtrip_and_corrupt_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'strategy_settings.json'
            s = StrategySettings(competitive_mode=True, normal_mode=False,
                                 team_play_mode='单人模式', circle_entry_mode='五阶段反跑')
            save_strategy(s, path)
            self.assertEqual(load_strategy(path), s)
            path.write_text('{broken', encoding='utf-8')
            self.assertEqual(load_strategy(path), StrategySettings())
            path.write_text(json.dumps({'normal_mode': True, 'competitive_mode': True}), encoding='utf-8')
            self.assertEqual(load_strategy(path), StrategySettings())

    def test_switch_helpers_are_exclusive(self):
        s = StrategySettings()
        self.assertTrue(s.switcher('competitive_mode', True).competitive_mode)
        self.assertFalse(s.switcher('competitive_mode', True).normal_mode)
        self.assertEqual(s.switcher('competitive_mode', False), s)


class DailySupplyTests(unittest.TestCase):
    def test_gate_due_uses_beijing_date(self):
        with tempfile.TemporaryDirectory() as folder:
            gate = DailySupplyGate(Path(folder) / 'state.json')
            morning = datetime(2026, 12, 21, 8, 59, tzinfo=timezone.utc)   # 北京 16:59
            self.assertTrue(gate.due(True, '09:00', morning))
            gate.mark_claimed(morning)
            self.assertFalse(gate.due(True, '09:00', morning))
            self.assertTrue(gate.due(True, '09:00', datetime(2026, 12, 22, 1, 1, tzinfo=timezone.utc)))  # 北京次日 09:01
            self.assertFalse(gate.due(True, '09:00', datetime(2026, 12, 22, 0, 30, tzinfo=timezone.utc)))  # 北京次日 08:30
            self.assertFalse(gate.due(False, '09:00', datetime(2026, 12, 22, 1, 0, tzinfo=timezone.utc)))
            early = datetime(2026, 12, 22, 0, 30, tzinfo=timezone.utc)      # 北京 08:30
            self.assertFalse(gate.due(True, '09:00', early))

    def make_runner(self):
        bot = Mock()
        bot.strategy = StrategySettings(daily_supply=True, daily_supply_time='09:00')
        bot.check_interrupt.return_value = False
        bot._wait_while_running.return_value = True
        bot.find_image.return_value = (False, 0.0, None)
        bot._load_img.return_value = None
        runner = DailySupplyRunner(bot)
        return bot, runner

    @patch('core.daily_supply.DailySupplyRunner._frame', return_value=(None, None))
    def test_claim_without_frame_aborts(self, _frame):
        bot, runner = self.make_runner()
        self.assertEqual(runner.claim(), 'aborted')

    @patch('core.daily_supply.DailySupplyRunner._frame')
    def test_claim_in_lobby_without_entry_returns_open_failed(self, frame):
        bot, runner = self.make_runner()
        info = {'screen_pos': (0, 0), 'border': (0, 0), 'real_client_size': (1920, 1080)}
        frame.return_value = (Mock(), info)
        runner.find_entry = Mock(return_value=None)
        runner._has_keyword = Mock(return_value=False)
        self.assertEqual(runner.claim(), 'open_failed_in_lobby')
        bot._human_click.assert_called()

    @patch('core.daily_supply.DailySupplyRunner._frame')
    def test_claim_loop_ignores_dark_buttons_and_stops(self, frame):
        bot, runner = self.make_runner()
        info = {'screen_pos': (0, 0), 'border': (0, 0), 'real_client_size': (1920, 1080)}
        frame.return_value = (Mock(), info)
        self.assertEqual(CLAIM_ROI, (1700, 300, 1860, 1010))
        self.assertEqual(CLOSE_ROI, (98, 1020, 222, 1078))
        self.assertEqual(runner.find_claims(None), [])


class PreStartSetupTests(unittest.TestCase):
    def setUp(self):
        self.info = {'screen_pos': (0, 0), 'border': (0, 0), 'real_client_size': (1920, 1080)}
        self.bot = Mock(strategy=StrategySettings(), stop_after_match=False)
        self.bot.check_interrupt.return_value = False
        self.bot._ground_input_allowed.return_value = True
        self.bot._wait_while_running.return_value = True
        self.bot._lobby_button.return_value = ('start', .98, (232, 966))
        self.bot._click_verified_action.return_value = True
        self.bot.mode_vision.detect.return_value.selected = 'normal'
        self.bot.capture_game_screen.side_effect = lambda: (object(), self.info)
        self.setup = PreStartSetup(self.bot)
        self.fixed = [call(153, 628), call(364, 679)]
        self.read_map = self.enterContext(patch('core.prestart.read_map_name'))

    def show_maps(self, *pages):
        # 只有实际切换才翻页；同一页的 OCR 序列耗尽后重复最后状态。
        reads = [iter(page) for page in pages]
        frames = [set() for _ in pages]

        def read(frame):
            self.assertEqual(self.bot._human_click.call_args_list, self.fixed)
            index = self.bot._click_verified_action.call_count
            self.assertLess(index, len(pages), '未确认新地图就多点了切换')
            self.assertLess(self.read_map.call_count, 100, '地图识别未有界停止')
            self.assertNotIn(frame, frames[index], '不能用同一帧重复确认')
            frames[index].add(frame)
            return next(reads[index], pages[index][-1])

        self.read_map.side_effect = read
        return frames

    def assert_map_switches(self, *names):
        self.assertEqual(self.bot._human_click.call_args_list, self.fixed)
        switches = self.bot._click_verified_action.call_args_list
        point = PRE_START_CLICK_POINTS['normal_map_switch']
        self.assertEqual(switches, [call((name, point), self.info, ANY) for name in names])
        for switch in switches:
            self.assertTrue(callable(switch.args[2]))

    def test_already_on_target_does_not_switch(self):
        self.bot.strategy = StrategySettings(map_name='泰戈')
        frames = self.show_maps(('泰戈',))
        self.assertTrue(self.setup.run(self.info, frame=object()))
        self.assertGreaterEqual(len(frames[0]), 2)
        self.assert_map_switches()

    def test_switch_requires_matching_frames_and_rechecks_changed_name(self):
        self.bot.strategy = StrategySettings(map_name='米拉玛')
        frames = self.show_maps(('泰戈', '艾伦格'), ('艾伦格', '米拉玛'))
        self.assertTrue(self.setup.run(self.info, frame=object()))
        self.assertGreaterEqual(len(frames[0]), 3)
        self.assertGreaterEqual(len(frames[1]), 3)
        self.assert_map_switches('艾伦格')

    def test_unreadable_map_without_arrows_defers_without_blind_clicks(self):
        self.show_maps((None,))
        self.assertIsNone(self.setup.run(self.info, frame=object()))
        self.assertGreaterEqual(self.read_map.call_count, 2)
        self.assert_map_switches()

    def test_switches_past_quick_join_and_unreadable_page_with_arrows(self):
        self.show_maps(('快速加入',), (None,), ('艾伦格',))
        with patch('core.prestart.map_switch_visible', return_value=True):
            self.assertTrue(self.setup.run(self.info, frame=object()))
        self.assert_map_switches('快速加入', '未识别地图')

    def test_unchanged_map_after_switch_waits_then_retries(self):
        frames = self.show_maps(('米拉玛',), ('米拉玛',), ('艾伦格',))
        self.assertTrue(self.setup.run(self.info, frame=object()))
        self.assertGreaterEqual(len(frames[1]), 4)
        self.assert_map_switches('米拉玛', '米拉玛')

    def test_return_to_first_map_keeps_searching_until_target(self):
        frames = self.show_maps(('米拉玛',), ('泰戈',), ('米拉玛',), ('艾伦格',))
        self.assertTrue(self.setup.run(self.info, frame=object()))
        for page in frames:
            self.assertGreaterEqual(len(page), 2)
        self.assert_map_switches('米拉玛', '泰戈', '米拉玛')

    def test_stop_during_switch_delay_does_not_advance_again(self):
        self.show_maps(('快速加入',), ('米拉玛',))
        self.bot._wait_while_running.side_effect = lambda delay: not self.bot._click_verified_action.called
        self.assertFalse(self.setup.run(self.info, frame=object()))
        self.assert_map_switches('快速加入')

    def test_interrupt_before_setup_skips_all_clicks(self):
        self.bot.check_interrupt.return_value = True
        self.assertFalse(self.setup.run(self.info, frame=object()))
        self.bot._human_click.assert_not_called()
        self.bot._click_verified_action.assert_not_called()
        self.read_map.assert_not_called()

    def test_interrupt_during_map_confirmation_prevents_switch(self):
        self.read_map.return_value = '米拉玛'
        self.bot.check_interrupt.side_effect = lambda: self.read_map.called
        self.assertFalse(self.setup.run(self.info, frame=object()))
        self.read_map.assert_called()
        self.assert_map_switches()

    def test_competitive_uses_latest_window_size_without_map_ocr(self):
        self.bot.strategy = StrategySettings(normal_mode=False, competitive_mode=True)
        self.bot.mode_vision.detect.return_value.selected = 'competitive'
        resized = {'screen_pos': (10, 20), 'border': (0, 0), 'real_client_size': (2560, 1440)}
        self.bot.capture_game_screen.side_effect = lambda: (object(), resized)
        self.assertTrue(self.setup.run(self.info, frame=object()))
        self.assertEqual(self.bot._human_click.call_args_list,
                         [call(154, 680), call(10 + int(368 * 4 / 3), 20 + int(735 * 4 / 3))])
        self.read_map.assert_not_called()
        self.bot._click_verified_action.assert_not_called()

    def test_run_without_strategy_is_noop(self):
        bot = Mock(strategy=None)
        self.assertFalse(PreStartSetup(bot).run({'screen_pos': (0, 0), 'border': (0, 0),
                                                 'real_client_size': (1920, 1080)}))


class LobbySideTaskTests(unittest.TestCase):
    """_lobby_side_tasks：每日补给/开局设置在大厅里按顺序执行且不阻塞开始。"""

    def make_bot(self):
        from logic.bot import PUBGSmartMarkerV9
        bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        bot.strategy = StrategySettings()
        bot._daily_done_this_match = False
        bot._prestart_done = False
        bot._daily_runner = Mock()
        bot._prestart = Mock()
        return bot

    def test_daily_supply_runs_once_then_prestart_then_allow_click(self):
        bot = self.make_bot()
        bot._daily_runner.maybe_claim.return_value = 'completed'
        bot._prestart.run.return_value = True
        self.assertFalse(bot._lobby_side_tasks(Mock(), Mock(), '12:00:00'))
        self.assertTrue(bot._daily_done_this_match)
        self.assertFalse(bot._lobby_side_tasks(Mock(), Mock(), '12:00:00'))
        self.assertTrue(bot._prestart_done)
        self.assertTrue(bot._lobby_side_tasks(Mock(), Mock(), '12:00:00'))
        bot._daily_runner.maybe_claim.assert_called_once_with()
        bot._prestart.run.assert_called_once()

    def test_transient_resize_during_setup_defers_matchmaking(self):
        bot = self.make_bot()
        bot._daily_done_this_match = True
        bot._prestart.run.return_value = None
        self.assertFalse(bot._lobby_side_tasks(Mock(), Mock(), '12:00:00'))
        self.assertFalse(bot._prestart_done)

    def test_map_selection_error_stops_matchmaking(self):
        bot = self.make_bot()
        bot._daily_done_this_match = True
        bot._prestart.run.side_effect = RuntimeError('未能确认目标地图')
        bot.request_stop = Mock()
        frame, info = object(), object()
        self.assertFalse(bot._lobby_side_tasks(frame, info, '12:00:00'))
        bot._prestart.run.assert_called_once_with(info, frame=frame)
        bot.request_stop.assert_called_once_with()
        self.assertFalse(bot._prestart_done)

    def test_skipped_daily_and_broken_daily_do_not_block_matchmaking(self):
        bot = self.make_bot()
        bot._daily_runner.maybe_claim.return_value = 'skipped'
        bot._prestart_done = True
        self.assertTrue(bot._lobby_side_tasks(None, None, '12:00:00'))
        self.assertFalse(bot._daily_done_this_match)
        bot._daily_runner.maybe_claim.side_effect = RuntimeError('ocr down')
        self.assertTrue(bot._lobby_side_tasks(None, None, '12:00:00'))

    def test_no_strategy_is_noop(self):
        bot = self.make_bot()
        bot.strategy = None
        self.assertTrue(bot._lobby_side_tasks(None, None, '12:00:00'))
        bot._daily_runner.maybe_claim.assert_not_called()


if __name__ == '__main__':
    unittest.main()

"""离线回归：不启动游戏，不切换窗口，不发送真实输入。"""
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import numpy as np

from core.flight import LandingDetector
from core.lobby import LobbyTabs
from core.strategy import StrategySettings
from logic.bot import PUBGSmartMarkerV9


class RunSafetyTests(unittest.TestCase):
    def setUp(self):
        bot = self.bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        bot.strategy = StrategySettings()
        bot.running = True
        bot.is_paused = False
        bot.pubg_hwnd = 101
        bot._input_lock = threading.RLock()
        bot._ground_keys = None
        bot.bring_pubg_to_front = Mock(return_value=False)
        bot.capture_game_screen = Mock(return_value=(None, None))
        bot.human_key_tap = Mock()
        bot.human_key_hold = Mock()
        bot.human_click = Mock()
        bot.rotate_mouse_raw = Mock()
        bot.check_interrupt = Mock(side_effect=lambda: not bot.running)
        self.enterContext(patch('builtins.print'))
        self.sleep = self.enterContext(patch('time.sleep'))
        self.processes = self.enterContext(patch('core.mixins.psutil.process_iter', return_value=[]))
        self.kill = self.enterContext(patch('core.mixins.os.system'))
        self.launch = self.enterContext(patch('core.mixins.os.startfile'))
        self.keyboard_focus = self.enterContext(patch('core.mixins.has_keyboard_focus', return_value=True))
        self.foreground = self.enterContext(patch('logic.bot.win32gui.GetForegroundWindow', return_value=101))
        self.enterContext(patch('logic.bot.win32gui.IsIconic', return_value=False))
        self.down = self.enterContext(patch('logic.bot.pydirectinput.keyDown', return_value=True))
        self.up = self.enterContext(patch('logic.bot.pydirectinput.keyUp', return_value=True))

    def test_only_successful_steam_request_marks_session_as_launched(self):
        bot = self.bot
        bot.game_session = Mock(launched=False)
        bot._wait_while_running = Mock(return_value=True)
        bot.bring_pubg_to_front.return_value = True
        self.processes.return_value = [Mock(info={'name': 'TslGame.exe'})]
        self.assertTrue(bot._launch_or_wait_for_pubg(window_only=True))
        self.launch.assert_not_called()
        self.assertFalse(bot.game_session.launched)
        self.processes.return_value = []
        self.launch.side_effect = OSError('Steam unavailable')
        self.assertFalse(bot._launch_or_wait_for_pubg(window_only=True))
        self.assertFalse(bot.game_session.launched)
        self.launch.side_effect = None
        self.assertTrue(bot._launch_or_wait_for_pubg(window_only=True))
        self.assertTrue(bot.game_session.launched)
        bot.game_session.attach.assert_called_with(bot.pubg_hwnd)

    def test_end_key_does_not_interrupt_task(self):
        bot = self.bot
        del bot.check_interrupt
        bot.check_power_safe = Mock(return_value=True)
        bot._key_down = Mock(side_effect=lambda vk: vk == 0x23)  # VK_END
        self.assertFalse(bot.check_interrupt())
        self.assertTrue(bot.running)
        self.assertFalse(bot.is_paused)
        bot.request_stop()
        self.assertTrue(bot.check_interrupt())

    def test_empty_password_never_uses_a_fallback_or_clicks(self):
        self.bot.secondary_password = ''
        self.bot.password_dialog = Mock()
        self.bot.capture_game_screen.return_value = Mock(), {}
        self.assertTrue(self.bot.handle_password_input(Mock(), {}))
        self.bot.human_click.assert_not_called()
        self.down.assert_not_called()
        self.assertTrue(self.bot.running)
        self.assertTrue(self.bot.is_paused)

    def test_password_is_not_logged_and_focus_loss_cancels_input(self):
        self.bot.secondary_password = '01234567'
        self.bot.password_dialog = Mock()
        self.bot._click_verified_action = Mock(return_value=True)
        self.foreground.side_effect = [101, 101, 102]
        info = {'screen_pos': (0, 0), 'border': (0, 0), 'real_client_size': (1280, 720)}
        self.bot.capture_game_screen.return_value = Mock(), info
        with patch('builtins.print') as log:
            self.assertTrue(self.bot.handle_secondary_password(Mock(), info))
        self.assertNotIn(self.bot.secondary_password, str(log.call_args_list))
        self.bot._click_verified_action.assert_not_called()
        self.down.assert_not_called()
        self.up.assert_not_called()
        self.assertTrue(self.bot.running)
        self.assertTrue(self.bot.is_paused)

    def test_stopped_before_launch_does_not_touch_game(self):
        self.bot.request_stop()
        self.assertFalse(self.bot._launch_or_wait_for_pubg())
        self.kill.assert_not_called()
        self.launch.assert_not_called()
        self.bot.bring_pubg_to_front.assert_not_called()

    def test_stop_during_launch_delay_prevents_launch(self):
        self.sleep.side_effect = lambda _: self.bot.request_stop()
        self.assertFalse(self.bot._launch_or_wait_for_pubg())
        self.sleep.assert_called_once()
        self.assertLessEqual(self.sleep.call_args.args[0], 0.1)
        self.launch.assert_not_called()
        self.bot.bring_pubg_to_front.assert_not_called()
        self.bot.human_key_tap.assert_not_called()

    def test_stop_during_window_polling_does_not_refocus(self):
        self.bot.bring_pubg_to_front.side_effect = self.bot.request_stop
        self.assertFalse(self.bot._launch_or_wait_for_pubg())
        self.launch.assert_called_once()
        self.bot.bring_pubg_to_front.assert_called_once()
        self.bot.human_key_tap.assert_not_called()

    def test_startup_accepts_delayed_keyboard_focus_without_reactivating_foreground(self):
        bot = self.bot
        del bot.bring_pubg_to_front
        bot._monitor_focus = False
        bot.find_pubg_window = Mock(return_value=101)
        self.keyboard_focus.return_value = False

        def settle(_):
            if request.called:
                self.keyboard_focus.return_value = True

        self.sleep.side_effect = settle
        with patch('core.mixins.win32gui.IsWindow', return_value=True), \
                patch('core.mixins.win32gui.BringWindowToTop') as top, \
                patch('core.mixins.win32gui.SetForegroundWindow') as activate, \
                patch('core.mixins.request_keyboard_focus') as request, patch('builtins.print') as log:
            self.assertTrue(bot._launch_or_wait_for_pubg(window_only=True))
            request.assert_called_once_with(101)
            top.assert_not_called()
            activate.assert_not_called()
            self.assertNotIn('等待 PUBG 键盘焦点', str(log.call_args_list))
            bot.human_click.assert_not_called()
            bot.human_key_tap.assert_not_called()

    def test_startup_distinguishes_missing_window_from_blocked_focus_and_recovers(self):
        bot = self.bot
        windows = iter([0, 101, 101, 101])

        def try_window():
            bot.pubg_hwnd = next(windows)
            return bot.bring_pubg_to_front.call_count == 4

        bot.bring_pubg_to_front.side_effect = try_window
        self.foreground.side_effect = lambda: 101 if bot.bring_pubg_to_front.call_count == 4 else 999
        with patch('builtins.print') as log:
            self.assertTrue(bot._launch_or_wait_for_pubg(window_only=True))
        messages = '\n'.join(str(c.args[0]) for c in log.call_args_list)
        self.assertIn('等待 PUBG 窗口创建', messages)
        self.assertEqual(messages.count('等待 PUBG 切到前台'), 1)
        self.assertIn('Alt+Tab', messages)
        self.assertNotIn('游戏仍在加载中', messages)
        bot.capture_game_screen.assert_not_called()
        bot.human_click.assert_not_called()

    def test_unstable_keyboard_focus_never_hands_off_or_reports_loading(self):
        bot = self.bot
        bot.bring_pubg_to_front.return_value = True
        self.keyboard_focus.return_value = False
        with patch('builtins.print') as log:
            self.assertFalse(bot._launch_or_wait_for_pubg())
        messages = '\n'.join(str(c.args[0]) for c in log.call_args_list)
        self.assertIn('等待 PUBG 键盘焦点', messages)
        self.assertNotIn('游戏仍在加载中', messages)
        bot.capture_game_screen.assert_not_called()
        bot.human_key_tap.assert_not_called()
        bot.human_click.assert_not_called()

    def check_cold_start_handoff(self, *, window_only, stop=False):
        bot = self.bot
        bot.game_session = Mock()
        bot.bring_pubg_to_front.return_value = True
        bot.capture_game_screen.return_value = (object(), {})
        bot.close_activity_popup = Mock(return_value=False)
        bot.password_dialog = Mock()
        bot.password_dialog.locate.return_value = True

        def wait(seconds):
            if seconds > 0 and bot.bring_pubg_to_front.called:
                if stop:
                    bot.request_stop()
                # 第一次激活后焦点又被切走，第二次激活才稳定。
                self.foreground.return_value = 999 if bot.bring_pubg_to_front.call_count == 1 else 101
            return bot.running

        bot._wait_while_running = wait
        self.assertEqual(bot._launch_or_wait_for_pubg(window_only=window_only), not stop)
        self.launch.assert_called_once()
        self.assertEqual(bot.bring_pubg_to_front.call_count, 1 if stop else 2)
        bot.game_session.attach.assert_called_with(101)
        if window_only or stop:
            bot.capture_game_screen.assert_not_called()
        else:
            bot.capture_game_screen.assert_called_once_with()
        for action in (bot.human_key_tap, bot.human_key_hold, bot.human_click,
                       bot.rotate_mouse_raw, self.down, self.up):
            action.assert_not_called()

    def test_auto_cold_start_rechecks_focus_before_capture(self):
        self.check_cold_start_handoff(window_only=False)

    def test_training_cold_start_rechecks_focus_before_handoff(self):
        self.check_cold_start_handoff(window_only=True)

    def test_auto_cold_start_stop_during_focus_wait(self):
        self.check_cold_start_handoff(window_only=False, stop=True)

    def test_training_cold_start_stop_during_focus_wait(self):
        self.check_cold_start_handoff(window_only=True, stop=True)

    def test_cold_start_without_activity_never_presses_escape(self):
        self.bot.bring_pubg_to_front.return_value = True
        self.bot.capture_game_screen.return_value = (np.zeros((1080, 1920, 3), np.uint8), {})
        self.bot.find_image = Mock(return_value=(True, 1, (1, 2)))
        self.assertTrue(self.bot._launch_or_wait_for_pubg())
        self.bot.human_key_tap.assert_not_called()

    def test_stop_during_popup_cleanup_cancels_remaining_keys(self):
        self.bot.activity_popup = Mock()
        self.bot.activity_popup.visible.return_value = True
        self.bot.bring_pubg_to_front.return_value = True
        self.bot.capture_game_screen.return_value = (object(), {})
        self.bot.find_image = Mock(return_value=(True, 1, (1, 2)))
        self.bot.human_key_tap.side_effect = lambda _: self.bot.request_stop()
        self.assertFalse(self.bot._launch_or_wait_for_pubg())
        self.bot.human_key_tap.assert_called_once_with('esc')

    def test_existing_process_waits_without_kill_launch_or_escape(self):
        self.processes.return_value = [Mock(info={'name': 'TslGame.exe'})]
        self.bot.bring_pubg_to_front.side_effect = [False, True]
        self.assertTrue(self.bot._launch_or_wait_for_pubg())
        self.kill.assert_not_called()
        self.launch.assert_not_called()
        self.bot.human_key_tap.assert_not_called()

    def test_training_cold_start_requests_steam_once_without_input(self):
        self.bot.bring_pubg_to_front.side_effect = [False, True]
        self.assertTrue(self.bot._launch_or_wait_for_pubg(window_only=True))
        self.launch.assert_called_once_with('steam://rungameid/578080')
        self.bot.human_key_tap.assert_not_called()
        self.bot.human_click.assert_not_called()
        self.bot.capture_game_screen.assert_not_called()

    def test_training_rejects_cursor_lobby_and_loading(self):
        self.bot.training_vision = Mock()
        self.bot.training_vision.standing.return_value = True
        self.bot.capture_game_screen.return_value = (object(), {})
        with patch('logic.bot.cursor_visible', return_value=True) as cursor:
            self.assertFalse(self.bot.training_ready())
            cursor.return_value = False
            for page in ('start_btn', 'password', 'loading', 'training'):
                self.bot.find_image = Mock(side_effect=lambda frame, name: (name == page, 1, None))
                self.assertEqual(self.bot.training_ready(), page == 'training')

    def test_unconfirmed_startup_never_sends_keys(self):
        self.bot.bring_pubg_to_front.return_value = True
        self.assertFalse(self.bot._launch_or_wait_for_pubg())
        self.launch.assert_called_once()
        self.kill.assert_not_called()
        self.bot.human_key_tap.assert_not_called()

    def run_auto_offline(self, window_valid, times):
        bot = self.bot
        bot.toggle_desktop_icons = Mock()
        bot._key_down = Mock(return_value=False)
        bot.is_waiting_for_jump = False
        bot._launch_or_wait_for_pubg = Mock()
        with patch('logic.bot.win32gui.IsWindow', return_value=window_valid), \
                patch('logic.bot.time.monotonic', side_effect=times):
            bot._run_auto()
        self.assertFalse(bot.running)
        bot._launch_or_wait_for_pubg.assert_not_called()
        self.kill.assert_not_called()
        self.launch.assert_not_called()
        bot.toggle_desktop_icons.assert_called_with(show=True)

    def test_missing_window_retries_then_stops_only_script(self):
        self.bot.bring_pubg_to_front.side_effect = [True, False, False, False]
        self.run_auto_offline(False, [0])
        self.assertEqual(self.bot.bring_pubg_to_front.call_count, 4)

    def test_watchdog_allows_two_minutes_and_stops_only_script_after_five(self):
        self.bot.bring_pubg_to_front.return_value = True
        self.run_auto_offline(True, [0, 121, 301])
        self.bot.capture_game_screen.assert_called_once()

    @patch('logic.bot.read_map_name', return_value='艾伦格')
    def test_match_requires_fresh_button_and_uses_latest_window_position(self, _map_name):
        bot = self.bot
        bot.party_vision = Mock()
        bot.party_vision.lobby_status.return_value = 'solo'
        bot.mode_vision = Mock()
        bot.mode_vision.detect.side_effect = lambda frame, info: None if frame == 'loading' else LobbyTabs('normal', {})
        bot._human_click = Mock()
        bot._human_react = Mock()
        info = {'screen_pos': (110, 50), 'border': (0, 0), 'real_client_size': (1280, 720)}
        bot.capture_game_screen.return_value = (Mock(), info)
        bot.find_image = Mock(side_effect=[(False, .4, None), (True, .99, (400, 540)),
                                           (True, .99, (960, 540))])
        self.assertFalse(bot._confirm_match_button((960, 540)))
        self.assertFalse(bot._confirm_match_button((960, 540)))
        bot._human_click.assert_not_called()
        self.assertTrue(bot._confirm_match_button((961, 540)))
        bot._human_click.assert_called_once_with(750, 410)
        self.foreground.return_value = 999
        self.assertFalse(bot._confirm_match_button((960, 540)))
        self.assertTrue(bot.running)
        self.assertTrue(bot.is_paused)
        self.assertEqual(bot._human_click.call_count, 1)

    @patch('logic.bot.read_map_name', return_value='艾伦格')
    def test_stuck_lobby_stops_after_three_attempts_and_loading_resets_limit(self, _map_name):
        bot = self.bot
        bot.bring_pubg_to_front.return_value = True
        bot._match_requested = False
        bot.match_log = Mock()
        bot._allow_match = Mock(return_value=True)
        bot._lobby_side_tasks = Mock(return_value=True)
        bot.handle_endgame = Mock(return_value=False)
        bot.damage_gate = Mock()
        bot._wait_while_running = Mock(return_value=True)
        bot.party_vision = Mock()
        bot.party_vision.lobby_status.return_value = 'solo'
        bot.mode_vision = Mock()
        bot.mode_vision.detect.side_effect = lambda frame, info: None if frame == 'loading' else LobbyTabs('normal', {})
        bot._human_click = Mock()
        bot._human_react = Mock()
        info = {'screen_pos': (0, 0), 'border': (0, 0), 'real_client_size': (1280, 720)}
        # 正常请求两次后进入加载；新一轮连续三次仍在原页面，再看见按钮就停止。
        frames = ['start_btn'] * 4 + ['loading'] + ['start_btn'] * 7
        bot.capture_game_screen.side_effect = [(frame, info) for frame in frames]
        bot.find_image = Mock(side_effect=lambda frame, name: (frame == name, .99, (960, 540)))
        self.run_auto_offline(True, range(100))
        bot.damage_gate.begin.assert_called_once()
        self.assertEqual(bot._human_click.call_args_list, [call(640, 360)] * 5)
        self.assertEqual(bot.match_log.begin.call_args_list, [call('发起匹配')] * 5)
        self.assertEqual(bot.capture_game_screen.call_count, len(frames))

    def test_missing_leave_button_does_not_click_a_fixed_position(self):
        bot = self.bot
        bot.find_best_target = Mock(return_value=({'id': 1, 'name': 'test'}, (2, 3), 151))
        bot.convert_to_screen = Mock(return_value=(123, 456))
        bot.find_image = Mock(return_value=(False, .1, None))
        bot._human_click = Mock()
        self.assertFalse(bot.smart_mark([], {}))
        bot._human_click.assert_not_called()
        self.assertFalse(bot.running)

    def test_startup_release_failure_stops_and_preserves_only_failed_keys_for_retry(self):
        self.bot._ground_keys = {'w': True, 'shift': True, 'd': False}
        self.up.side_effect = [False, True, True]
        with self.assertRaisesRegex(RuntimeError, '仍有移动键未释放'):
            self.bot.ensure_keys_released()
        self.assertFalse(self.bot.running)
        self.assertEqual(self.bot._ground_keys, {'w': True, 'shift': False, 'd': False})
        self.bot.request_stop()
        self.assertEqual(self.up.call_args_list, [call(k, _pause=False) for k in ('w', 'shift', 'w')])
        self.assertFalse(any(self.bot._ground_keys.values()))

    def test_startup_release_is_safe_with_no_keys_or_already_released_keys(self):
        self.bot.ensure_keys_released()
        self.up.assert_not_called()
        self.bot._ground_keys = {'w': False, 'shift': True}
        self.bot.ensure_keys_released()
        self.bot.ensure_keys_released()
        self.up.assert_called_once_with('shift', _pause=False)
        self.assertFalse(any(self.bot._ground_keys.values()))
        self.assertTrue(self.bot.running)

    def test_mark_requires_coordinates_and_successful_jump(self):
        self.bot.find_best_target = Mock(return_value=({'id': 1, 'name': 'test'}, (2, 3), 50))
        self.bot.convert_to_screen = Mock(return_value=(None, None))
        self.bot.wait_for_jump = Mock()
        self.assertIs(self.bot.smart_mark([], {}), False)
        self.bot.human_click.assert_not_called()
        self.bot.wait_for_jump.assert_not_called()
        self.bot.convert_to_screen.return_value = (100, 200)
        mark = self.enterContext(patch('logic.bot.LandingMap.mark_jump', return_value=False))
        self.assertFalse(self.bot.smart_mark([], {}))
        self.bot.wait_for_jump.assert_not_called()
        self.assertEqual(mark.call_count, 3)
        self.assertFalse(self.bot.running)
        self.bot.running = True
        mark.return_value = True
        for result in (False, None, True):
            self.bot.wait_for_jump.return_value = result
            self.assertIs(self.bot.smart_mark([], {}), result is True)
            self.assertFalse(self.bot.is_waiting_for_jump)
        self.bot.wait_for_jump.side_effect = RuntimeError('capture failed')
        with self.assertRaises(RuntimeError):
            self.bot.smart_mark([], {})
        self.assertFalse(self.bot.is_waiting_for_jump)

    def prepare_flight(self):
        bot = self.bot
        bot.image_dir = Path(__file__).resolve().parents[1] / 'image'
        bot.flying_ui_template = bot._load_img('flying_ui.png')
        bot.speed_ui_template = bot._load_img('flying_ui2.png')
        bot.find_target_on_compass = Mock(return_value=None)
        bot.get_radar_distance = Mock(return_value=10)
        bot.handle_endgame = Mock(return_value=False)
        bot.capture_game_screen.return_value = (np.zeros((8, 8, 3), dtype=np.uint8), {})
        self.window = {'game_size': (1920, 1080), 'screen_pos': (0, 0), 'border': (0, 0)}
        # 跳过开场校准，随后按可控的时钟推进平飞和俯冲。
        self.clock = self.enterContext(patch('logic.bot.time'))
        self.clock.time.side_effect = [0, 5, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        self.clock.monotonic.return_value = 1.0

    def test_flight_pause_resume_then_stop_releases_keys(self):
        self.prepare_flight()
        bot = self.bot
        frame = bot.capture_game_screen.return_value
        def capture():
            if bot.capture_game_screen.call_count == 3:
                bot.toggle_pause()
                self.assertFalse(any(bot._ground_keys.values()))
                bot.toggle_pause()
            elif bot.capture_game_screen.call_count == 4:
                bot.request_stop()
            return frame
        bot.capture_game_screen.side_effect = capture
        self.assertFalse(bot.execute_ai_bot_behavior(self.window))
        self.assertIsNone(bot._ground_keys)
        self.assertEqual([c.args[0] for c in self.down.call_args_list].count('w'), 2)
        self.assertCountEqual([c.args[0] for c in self.up.call_args_list],
                              [c.args[0] for c in self.down.call_args_list])
        self.assertIn(call('shift', _pause=False), self.up.call_args_list)
        self.assertIn(call('d', _pause=False), self.up.call_args_list)

    def test_flight_exception_releases_held_key_and_propagates(self):
        self.prepare_flight()
        self.bot.capture_game_screen.side_effect = RuntimeError('frame lost')
        with self.assertRaisesRegex(RuntimeError, 'frame lost'):
            self.bot.execute_ai_bot_behavior(self.window)
        self.up.assert_called_once_with('w', _pause=False)
        self.assertIsNone(self.bot._ground_keys)

    def test_dive_timeout_is_not_a_confirmed_landing(self):
        self.prepare_flight()
        self.clock.time.side_effect = [0, 5, 5, 6, 7, 8, 39]
        self.assertIs(self.bot.execute_ai_bot_behavior(self.window), False)
        self.up.assert_called_once_with('w', _pause=False)
        self.assertIsNone(self.bot._ground_keys)

    def landing_frames(self):
        # 空中和地面都有血条和医疗十字。右侧按键提示处放一个比实录更强的干扰。
        ground = np.zeros((1080, 1920, 3), np.uint8)
        ground[1030:1050, 754:1166] = 230
        ground[996:1016, 1105:1109] = 120
        ground[1004:1008, 1099:1116] = 120
        ground[505:520, 1742:1769] = self.bot.flying_ui_template
        air = ground.copy()
        air[719:734, 492:519] = self.bot.flying_ui_template
        air[547:562, 1453:1488] = self.bot.speed_ui_template
        return air, ground

    def test_confirmed_landing_ignores_right_hand_hint(self):
        self.prepare_flight()
        air, ground = self.landing_frames()
        self.clock.time.side_effect = [0, 5, 5, 6, 7, 8, 17, 17, 18, 18, 19, 19, 20, 20, 39]
        self.bot.capture_game_screen.side_effect = [(air, {})] * 2 + [(ground, {})] * 3
        self.assertIs(self.bot.execute_ai_bot_behavior(self.window), True)
        self.assertEqual(self.bot.capture_game_screen.call_count, 5)
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call('n'), call('v')])
        self.assertIsNone(self.bot._ground_keys)
        self.assertCountEqual([c.args[0] for c in self.up.call_args_list], ['w', 'shift', 'd'])

    def test_landing_needs_consecutive_valid_frames_without_either_gauge(self):
        self.prepare_flight()
        air, ground = self.landing_frames()
        detector = LandingDetector(self.bot.flying_ui_template, self.bot.speed_ui_template)
        altitude_only, speed_only = air.copy(), air.copy()
        altitude_only[547:562, 1453:1488] = 0
        speed_only[719:734, 492:519] = 0
        self.assertFalse(detector.update(air))
        for interrupted in (speed_only, altitude_only, None, np.zeros_like(air)):
            self.assertFalse(detector.update(ground))
            self.assertFalse(detector.update(ground))
            self.assertFalse(detector.update(interrupted))
        self.assertEqual([detector.update(ground) for _ in range(3)], [False, False, True])

    def test_unseen_flight_requires_ground_stance_not_just_health(self):
        self.prepare_flight()
        _, ground = self.landing_frames()
        detector = LandingDetector(self.bot.flying_ui_template, self.bot.speed_ui_template)
        for _ in range(5):
            self.assertFalse(detector.update(ground))
        ground[979:1021, 720:726] = 230
        ground[987:991, 714:740] = 230
        self.assertEqual([detector.update(ground) for _ in range(3)], [False, False, True])

    def test_late_landing_rechecked_with_keys_released(self):
        self.prepare_flight()
        air, ground = self.landing_frames()
        self.clock.time.side_effect = [0, 5, 5, 6, 7, 8, 17, 17, 37, 37, 39]

        def capture():
            count = self.bot.capture_game_screen.call_count
            if count > 3:
                self.assertFalse(any(self.bot._ground_keys.values()))
            return (air if count <= 2 else ground), {}

        self.bot.capture_game_screen.side_effect = capture
        self.assertTrue(self.bot.execute_ai_bot_behavior(self.window))
        self.assertEqual(self.bot.capture_game_screen.call_count, 6)
        self.bot.human_key_tap.assert_called_with('v')

    def test_recheck_does_not_land_while_still_airborne(self):
        self.prepare_flight()
        air, _ = self.landing_frames()
        self.clock.time.side_effect = [0, 5, 5, 6, 7, 8, 17, 17, 39]
        self.bot.capture_game_screen.return_value = (air, {})
        self.assertFalse(self.bot.execute_ai_bot_behavior(self.window))
        self.assertEqual(self.bot.capture_game_screen.call_count, 8)
        self.bot.human_key_tap.assert_called_once_with('n')
        self.assertIsNone(self.bot._ground_keys)

    def test_stop_during_landing_recheck_skips_view_and_ground(self):
        self.prepare_flight()
        air, ground = self.landing_frames()
        self.clock.time.side_effect = [0, 5, 5, 6, 7, 8, 17, 17, 39]

        def capture():
            if self.bot.capture_game_screen.call_count == 5:
                self.bot.request_stop()
            return (air if self.bot.capture_game_screen.call_count <= 2 else ground), {}

        self.bot.capture_game_screen.side_effect = capture
        self.assertFalse(self.bot.execute_ai_bot_behavior(self.window))
        self.bot.human_key_tap.assert_called_once_with('n')
        self.assertIsNone(self.bot._ground_keys)

    def test_landing_camera_failure_waits_for_manual_view_without_replaying_keys(self):
        bot = self.bot
        self.prepare_flight()
        bot._fly_to_landing = Mock(return_value=True)
        bot.rotate_mouse_raw.side_effect = OSError('camera unavailable')

        def resume(seconds):
            if bot.is_paused:
                self.assertIn('HOME', bot.pause_hint)
                self.assertIsNone(bot._ground_keys)
                bot.toggle_pause()
            return bot.running
        bot._wait_while_running = Mock(side_effect=resume)
        self.assertTrue(bot.execute_ai_bot_behavior(self.window))
        self.assertFalse(bot.is_paused)
        bot.rotate_mouse_raw.assert_called_once()
        bot.human_key_tap.assert_called_once_with('n')

    def test_landing_view_interrupted_can_be_stopped_before_ground(self):
        bot = self.bot
        self.prepare_flight()
        bot._fly_to_landing = Mock(return_value=True)
        bot.rotate_mouse_raw.return_value = False

        def stop(seconds):
            if bot.is_paused:
                bot.request_stop()
            return bot.running
        bot._wait_while_running = Mock(side_effect=stop)
        self.assertFalse(bot.execute_ai_bot_behavior(self.window))
        self.assertFalse(bot.running)
        bot.human_key_tap.assert_called_once_with('n')

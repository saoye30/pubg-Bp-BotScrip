"""模拟进程和临时 INI，不访问或关闭真实游戏。"""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import psutil
import win32con

from core.pubg_settings import AutoGameSession, ProfileRecoveryError, fixed_config
from core.strategy import StrategySettings
from main import DashboardApp


class AutoGameSessionTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / 'GameUserSettings.ini'
        self.original = b'\xef\xbb\xbf[/Script/TslGame.TslGameUserSettings]\r\nResolutionSizeX=2560\r\nScreenScale=93.0\r\nCultureName=en-US\r\nColorBlindType=2\r\nInGameCustomFrameRateLimit=144.000000\r\n[Other]\r\nCultureName=keep\r\n'
        self.path.write_bytes(self.original)
        self.old = self.path.with_suffix('.ini.codex-backup')
        self.old.write_bytes(b'manual')
        self.enterContext(patch('builtins.print'))
        self.screen = self.enterContext(patch('core.pubg_settings.display_size', return_value=(1920, 1080)))
        self.running = self.enterContext(patch('core.pubg_settings.game_running', return_value=False))
        self.proc = self.enterContext(patch('psutil.Process')).return_value
        self.proc.pid = 728
        self.proc.name.return_value = 'TslGame.exe'
        self.proc.is_running.return_value = True
        self.window = self.enterContext(patch('win32process.GetWindowThreadProcessId', return_value=(11, 728)))
        self.is_window = self.enterContext(patch('win32gui.IsWindow', return_value=True))
        self.close = self.enterContext(patch('win32gui.PostMessage'))
        self.confirm = Mock(return_value=True)
        self.session = AutoGameSession(self.path)
        self.session.begin()
        self.session.launched = True  # 模拟 Steam 启动成功。

    def test_fixed_profile_before_launch_and_exact_restore_without_attachment(self):
        raw = self.path.read_bytes()
        self.assertEqual(self.session.backup.read_bytes(), self.original)
        self.assertTrue(raw.startswith(b'\xef\xbb\xbf'))
        self.assertNotIn(b'\n', raw.replace(b'\r\n', b''))
        for value in (b'CultureName=zh-CN', b'ColorBlindType=0', b'LobbyFrameRateLimitType=Fixed_60',
                      b'InGameFrameRateLimitType=Customizable', b'InGameCustomFrameRateLimit=60.000000',
                      b'FrameRateLimit=60.000000', b'bUseInGameSmoothedFrameRate=False',
                      b'ResolutionSizeX=1920', b'ResolutionSizeY=1080', b'ScreenScale=100.000000',
                      b'LastUserConfirmedResolutionSizeX=1920', b'LastUserConfirmedResolutionSizeY=1080',
                      b'FullscreenMode=1', b'LastConfirmedFullscreenMode=1', b'sg.ResolutionQuality=100.000000'):
            self.assertIn(value, raw.split(b'\r\n'))
        self.assertIn(b'[Other]\r\nCultureName=keep\r\n', raw)
        self.session.finish()
        self.session.finish()
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_task_keys_are_temporary_and_recovery_accepts_old_backups_but_not_edited_keys(self):
        self.session.finish()
        original = self.original.replace(b'[Other]', b'CustomInputSettins=(ActionKeyList=((Key=G)),AxisKeyList=())\r\n[Other]')
        self.path.write_bytes(original)
        session = AutoGameSession(self.path)
        session.begin()
        try:
            self.assertIn(b'ActionKeyList=()', self.path.read_bytes())
            self.assertEqual(session.backup.read_bytes(), original)
        finally:
            session.finish()
        self.assertEqual(self.path.read_bytes(), original)
        session.backup.write_bytes(original)
        legacy = fixed_config(original, (2560, 1440), default_keys=False)
        self.assertIn(b'Key=G', legacy)
        self.path.write_bytes(legacy.replace(b'Key=G', b'Key=J'))
        with self.assertRaises(ProfileRecoveryError):
            AutoGameSession(self.path).recover_pending()
        self.assertEqual(session.backup.read_bytes(), original)
        self.assertIn(b'Key=J', self.path.read_bytes())
        self.path.write_bytes(legacy)
        self.assertTrue(AutoGameSession(self.path).recover_pending())
        self.assertEqual(self.path.read_bytes(), original)

    def test_monitor_changes_between_tasks_and_each_task_restores_the_original(self):
        self.session.finish()
        for size, mode in [((2560, 1440), '2'), ((3840, 2160), '2'), ((1920, 1200), '2'),
                           ((1366, 768), '2'), ((1920, 1080), '1')]:
            with self.subTest(size=size):
                self.screen.return_value = size
                session = AutoGameSession(self.path)
                session.begin()
                raw = self.path.read_bytes()
                self.assertIn(f'FullscreenMode={mode}'.encode(), raw.splitlines())
                self.assertIn(f'LastConfirmedFullscreenMode={mode}'.encode(), raw.splitlines())
                self.assertIn(b'ResolutionSizeX=1920', raw.splitlines())
                self.assertIn(b'ResolutionSizeY=1080', raw.splitlines())
                self.assertEqual(fixed_config(raw, size), raw)
                session.finish()
                self.assertEqual(self.path.read_bytes(), self.original)

    def test_display_detection_failure_does_not_publish_backup(self):
        self.session.finish()
        self.screen.side_effect = RuntimeError('display unavailable')
        with self.assertRaisesRegex(RuntimeError, 'display unavailable'):
            AutoGameSession(self.path).begin()
        self.assertFalse(self.session.backup.exists())
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_running_game_with_wrong_window_mode_is_not_rewritten(self):
        borderless = self.path.read_bytes()
        self.session.finish()
        self.path.write_bytes(borderless)
        self.running.return_value = True
        self.screen.return_value = (2560, 1440)
        with self.assertRaisesRegex(RuntimeError, '退出 PUBG'):
            AutoGameSession(self.path).begin()
        self.screen.assert_called_with(running=True)
        self.assertEqual(self.path.read_bytes(), borderless)
        self.assertFalse(self.session.backup.exists())

    def test_scale_and_resolution_are_section_scoped(self):
        raw = (b'[/Script/Engine.GameUserSettings]\nResolutionSizeY=720\n'
               b'[ScalabilityGroups]\nsg.ResolutionQuality = 85 ; scale\nsg.ShadowQuality=2\n'
               b'[/Script/TslGame.TslGameUserSettings]\nScreenScale=70\nFullscreenMode=0\n'
               b'[Other]\nResolutionSizeX=800\nScreenScale=77\nsg.ResolutionQuality=65')
        result = fixed_config(raw, (2560, 1440))
        self.assertIn(b'ResolutionSizeY=1080\n[ScalabilityGroups]', result)
        self.assertIn(b'sg.ResolutionQuality = 100.000000 ; scale\nsg.ShadowQuality=2', result)
        self.assertIn(b'ScreenScale=100.000000\nFullscreenMode=2', result)
        self.assertTrue(result.endswith(raw[raw.index(b'[Other]'):]))
        self.assertEqual(fixed_config(result, (2560, 1440)), result)

    def test_running_game_rejects_changes_before_writing(self):
        prepared = self.path.read_bytes()
        self.session.finish()
        self.running.return_value = True
        with self.assertRaisesRegex(RuntimeError, '退出 PUBG'):
            AutoGameSession(self.path).begin()
        self.assertFalse(self.session.backup.exists())
        self.assertEqual(self.path.read_bytes(), self.original)
        self.path.write_bytes(prepared)
        active = AutoGameSession(self.path)
        active.begin()
        active.attach(81)
        active.confirm_exit = self.confirm
        active.finish()
        self.confirm.assert_not_called()
        self.close.assert_not_called()
        self.assertFalse(self.session.backup.exists())

    def test_no_write_when_staged_backup_fails_or_a_previous_session_is_pending(self):
        with self.assertRaises(RuntimeError):
            AutoGameSession(self.path).begin()
        self.assertEqual(self.session.backup.read_bytes(), self.original)
        self.session.finish()
        with patch('core.pubg_settings.os.link', side_effect=OSError('backup failed')):
            with self.assertRaises(OSError):
                AutoGameSession(self.path).begin()
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertFalse(self.session.backup.exists())

    def leave_pending(self):
        self.running.return_value = True
        with self.assertRaises(ProfileRecoveryError):
            self.session.finish()
        self.running.return_value = False

    def test_live_session_is_not_recovered_before_steam_opens_a_window(self):
        other = AutoGameSession(self.path)
        for operation in (other.begin, other.recover_pending, other.archive_pending, other.restore_pending):
            with self.subTest(operation=operation.__name__), self.assertRaisesRegex(ProfileRecoveryError, '另一个任务'):
                operation()
        self.assertEqual(self.session.backup.read_bytes(), self.original)
        self.assertEqual(self.path.read_bytes(), self.session.prepared)
        self.session.finish()

    def test_restart_recovers_only_once_even_after_changing_monitor(self):
        self.leave_pending()
        self.screen.side_effect = RuntimeError('must not query desktop')
        for size in ((1920, 1080), (3840, 2160)):
            with self.subTest(size=size):
                self.session.backup.write_bytes(self.original)
                self.path.write_bytes(fixed_config(self.original, size))
                restart = AutoGameSession(self.path)
                self.assertTrue(restart.recover_pending())
                self.assertFalse(restart.recover_pending())
                self.assertEqual(self.path.read_bytes(), self.original)
                self.assertFalse(self.session.backup.exists())
        self.close.assert_not_called()

    def test_next_task_backs_up_original_instead_of_stale_temporary_profile(self):
        self.leave_pending()
        self.screen.return_value = (2560, 1440)
        next_task = AutoGameSession(self.path)
        next_task.begin()
        self.assertEqual(next_task.backup.read_bytes(), self.original)
        self.assertEqual(self.path.read_bytes(), fixed_config(self.original, (2560, 1440)))
        next_task.finish()
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_pending_edit_is_not_overwritten_by_startup_or_task_launch(self):
        self.leave_pending()
        changed = self.path.read_bytes() + b'; personal change\r\n'
        self.path.write_bytes(changed)
        pending = AutoGameSession(self.path)
        for operation in (pending.recover_pending, pending.begin):
            with self.assertRaisesRegex(ProfileRecoveryError, '归档旧备份'):
                operation()
            self.assertEqual(self.path.read_bytes(), changed)
            self.assertEqual(self.session.backup.read_bytes(), self.original)

    def test_mutation_during_process_check_cannot_overwrite_new_data(self):
        self.leave_pending()
        def edit():
            self.path.write_bytes(b'edited during check')
            return False
        self.running.side_effect = edit
        with self.assertRaisesRegex(ProfileRecoveryError, '校验期间'):
            AutoGameSession(self.path).recover_pending()
        self.assertEqual(self.path.read_bytes(), b'edited during check')
        self.assertEqual(self.session.backup.read_bytes(), self.original)

    def test_recovery_retries_after_locked_file_without_replacing_active_settings(self):
        self.leave_pending()
        pending = AutoGameSession(self.path)
        with patch('core.pubg_settings.os.replace', side_effect=PermissionError('busy')):
            with self.assertRaisesRegex(ProfileRecoveryError, 'busy'):
                pending.recover_pending()
        self.assertEqual(self.session.backup.read_bytes(), self.original)
        self.assertEqual(self.path.read_bytes(), self.session.prepared)
        self.assertTrue(pending.recover_pending())

    def test_dashboard_startup_recovers_before_controller_initialization(self):
        self.leave_pending()
        app = DashboardApp.__new__(DashboardApp)
        app._append_log = Mock()
        with patch('core.pubg_settings.locate_settings', return_value=self.path), patch('main.threading.Thread'):
            app._start_initialize()
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertFalse(self.session.backup.exists())
        self.assertIn('已自动恢复', str(app._append_log.call_args_list))

    def test_dashboard_close_rechecks_failed_session_without_sending_another_close(self):
        self.session.finish()
        app = DashboardApp.__new__(DashboardApp)
        app._confirm_game_exit = self.confirm
        app.controller = Mock(running=True)
        app._session_path = self.path
        app._pending_restores = {}
        app._append_log = Mock()
        app.root, app.worker, app.yolo_overlay = Mock(), None, None
        def run():
            session = app.controller.game_session
            session.launched = True
            session.attach(81)
            self.proc.wait.side_effect = psutil.TimeoutExpired(30)
        with self.assertRaises(ProfileRecoveryError):
            app._run_game_session(run)
        self.assertIn(self.path, app._pending_restores)
        self.assertTrue(self.session.backup.exists())
        app._finish_close()
        self.confirm.assert_called_once_with()
        self.close.assert_called_once_with(81, win32con.WM_CLOSE, 0, 0)
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertFalse(self.session.backup.exists())
        app.root.destroy.assert_called_once()

    def test_unattached_running_game_preserves_backup(self):
        self.running.return_value = True
        with self.assertRaises(RuntimeError):
            self.session.finish()
        self.assertEqual(self.session.backup.read_bytes(), self.original)
        self.close.assert_not_called()

    def test_f8_cancellation_uses_same_profile_and_cleanup(self):
        app = DashboardApp.__new__(DashboardApp)
        app._confirm_game_exit = self.confirm
        bot = app.controller = Mock(running=True)
        app._launch_worker = lambda title, action: action()
        bot.enter_training.return_value = False
        app._session_path = str(self.path)
        with patch('main.AutoGameSession') as factory:
            active = factory.return_value
            bot.bring_pubg_to_front.side_effect = lambda: active.begin.assert_called_once() or True
            app.start_test()
            factory.assert_called_once_with(str(self.path))
            active.attach.assert_called_once_with(bot.pubg_hwnd)
            active.finish.assert_called_once_with()
            self.assertIsNone(bot.game_session)

    def test_archive_is_explicit_and_preserves_both_versions(self):
        pending = AutoGameSession(self.path)
        current = self.path.read_bytes()
        self.running.return_value = True
        with self.assertRaises(ProfileRecoveryError):
            self.session.finish()
        with self.assertRaises(RuntimeError):
            pending.archive_pending()
        self.running.return_value = False
        archive = pending.archive_pending()
        self.assertEqual(archive.read_bytes(), self.original)
        self.assertEqual(self.path.read_bytes(), current)
        self.assertFalse(self.session.backup.exists())
        pending.begin()
        pending.finish()
        self.assertEqual(self.path.read_bytes(), current)
        self.assertEqual(archive.read_bytes(), self.original)

    def test_does_not_close_independently_started_game(self):
        self.session.launched = False
        self.session.attach(81)
        self.session.confirm_exit = self.confirm
        self.running.return_value = True
        with self.assertRaisesRegex(RuntimeError, '仍有 PUBG'):
            self.session.finish()
        self.confirm.assert_not_called()
        self.close.assert_not_called()
        self.assertEqual(self.session.backup.read_bytes(), self.original)

    def test_corrupted_backup_and_concurrent_edit_are_not_restored(self):
        self.path.write_bytes(b'concurrent edit')
        with self.assertRaisesRegex(RuntimeError, '其他程序修改'):
            self.session.finish()
        self.session.backup.write_bytes(b'[Other]\nCultureName=en-US')
        with self.assertRaisesRegex(RuntimeError, '备份内容'):
            self.session.recover_pending()
        with self.assertRaises(ValueError):
            AutoGameSession(self.path).restore_pending()
        self.assertEqual(self.path.read_bytes(), b'concurrent edit')
        self.assertTrue(self.session.backup.exists())

    def test_failed_replace_leaves_original_and_cleans_staging(self):
        self.session.finish()
        with patch('core.pubg_settings.os.replace', side_effect=PermissionError('busy')):
            with self.assertRaises(PermissionError):
                AutoGameSession(self.path).begin()
        self.assertFalse(self.session.backup.exists())
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertFalse(list(self.path.parent.glob('.pubg-afk-*')))

    def test_preserve_comments_and_equivalent_fps_and_reject_invalid_sections(self):
        header = b'[/Script/TslGame.TslGameUserSettings]\n'
        raw = header + b'  ColorBlindType = 2 ; old\nFrameRateLimit=60.0\nCultureName=en-US'
        result = fixed_config(raw)
        self.assertIn(b'  ColorBlindType = 0 ; old\nFrameRateLimit=60.0\nCultureName=zh-CN\n', result)
        self.assertEqual(fixed_config(result), result)
        for bad in (b'[Other]\nColorBlindType=0', header + header, header + b'\x00'):
            with self.assertRaises(ValueError):
                fixed_config(bad)

    def test_normal_exit_restores_after_process_exits_and_preserves_manual_backup(self):
        self.session.attach(81)
        self.session.confirm_exit = self.confirm
        def confirm():
            self.close.assert_not_called()
            return True
        self.confirm.side_effect = confirm
        self.path.write_bytes(b'changed')
        def on_wait(timeout):
            self.assertEqual(self.path.read_bytes(), b'changed')
            self.close.assert_called_once_with(81, win32con.WM_CLOSE, 0, 0)
        self.proc.wait.side_effect = on_wait
        self.session.finish()
        self.confirm.assert_called_once_with()
        self.proc.wait.assert_called_once_with(timeout=30)
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertEqual(self.old.read_bytes(), b'manual')
        self.assertFalse(self.session.backup.exists())

    def assert_exit_blocked(self):
        current = self.path.read_bytes()
        with self.assertRaises(ProfileRecoveryError):
            self.session.finish()
        self.close.assert_not_called()
        self.proc.wait.assert_not_called()
        self.assertEqual(self.path.read_bytes(), current)
        self.assertEqual(self.session.backup.read_bytes(), self.original)

    def test_exit_without_confirmation_callback_is_denied_by_default(self):
        self.session.attach(81)
        self.assertIsNone(self.session.confirm_exit)
        self.assert_exit_blocked()

    def test_cancelled_exit_keeps_current_settings_and_backup(self):
        self.session.attach(81)
        self.session.confirm_exit = self.confirm
        self.confirm.return_value = False
        self.path.write_bytes(b'game still running')
        self.assert_exit_blocked()
        self.confirm.assert_called_once_with()

    def test_truthy_non_boolean_does_not_authorize_exit(self):
        self.session.attach(81)
        self.session.confirm_exit = self.confirm
        self.confirm.return_value = 1  # 等于 True，但不是明确的布尔确认。
        self.assert_exit_blocked()
        self.confirm.assert_called_once_with()

    def test_already_exited_process_restores_without_confirmation(self):
        self.session.attach(81)
        self.session.confirm_exit = self.confirm
        self.proc.is_running.return_value = False
        self.session.finish()
        self.confirm.assert_not_called()
        self.close.assert_not_called()
        self.proc.wait.assert_not_called()
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertFalse(self.session.backup.exists())

    def test_process_exiting_during_confirmation_is_not_signalled(self):
        self.session.attach(81)
        def confirm():
            self.proc.is_running.return_value = False
            return True
        self.confirm.side_effect = confirm
        self.session.confirm_exit = self.confirm
        self.session.finish()
        self.confirm.assert_called_once_with()
        self.close.assert_not_called()
        self.proc.wait.assert_not_called()
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertFalse(self.session.backup.exists())

    def test_invalid_window_is_not_offered_for_confirmation(self):
        self.session.attach(81)
        self.session.confirm_exit = self.confirm
        self.is_window.return_value = False
        self.assert_exit_blocked()
        self.confirm.assert_not_called()

    def test_window_owner_changed_during_confirmation_is_never_closed(self):
        self.session.attach(81)
        def confirm():
            self.window.return_value = (11, 999)
            return True
        self.confirm.side_effect = confirm
        self.session.confirm_exit = self.confirm
        self.assert_exit_blocked()
        self.confirm.assert_called_once_with()

    def test_different_window_owner_is_never_closed(self):
        self.session.attach(81)
        self.session.confirm_exit = self.confirm
        self.window.return_value = (11, 999)
        with self.assertRaises(RuntimeError):
            self.session.finish()
        self.confirm.assert_not_called()
        self.close.assert_not_called()
        self.assertEqual(self.session.backup.read_bytes(), self.original)

    def test_pending_backup_cannot_be_overwritten_or_restored_while_running(self):
        self.session.attach(81)
        self.session.confirm_exit = self.confirm
        self.path.write_bytes(b'new')
        self.proc.wait.side_effect = psutil.TimeoutExpired(30)
        with self.assertRaises(RuntimeError):
            self.session.finish()
        self.proc.wait.assert_called_once_with(timeout=30)
        self.running.return_value = True
        other = AutoGameSession(self.path)
        with self.assertRaises(RuntimeError):
            other.begin()
        with self.assertRaises(RuntimeError):
            other.restore_pending()
        self.assertEqual(self.path.read_bytes(), b'new')
        self.running.return_value = False
        other.restore_pending()
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_cancel_before_attaching_does_not_signal_game(self):
        self.session.confirm_exit = self.confirm
        self.session.finish()
        self.confirm.assert_not_called()
        self.close.assert_not_called()
        self.assertFalse(self.session.backup.exists())

    def test_remaining_game_processes_can_exit_before_restore(self):
        self.session.attach(81)
        self.session.confirm_exit = self.confirm
        self.running.side_effect = [True, True, False]
        self.path.write_bytes(b'finishing')
        with patch('core.pubg_settings.monotonic', side_effect=[0, 4, 4.25]), \
                patch('core.pubg_settings.sleep') as sleep:
            sleep.side_effect = lambda _: self.assertEqual(self.path.read_bytes(), b'finishing')
            self.session.finish()
        self.assertEqual(sleep.call_count, 2)
        self.close.assert_called_once_with(81, win32con.WM_CLOSE, 0, 0)
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertFalse(self.session.backup.exists())

    def test_another_running_game_blocks_restore_at_shared_deadline(self):
        self.session.attach(81)
        self.running.return_value = True
        self.path.write_bytes(b'other game')
        with patch('core.pubg_settings.monotonic', return_value=0) as clock, \
                patch('core.pubg_settings.sleep') as sleep, self.assertRaisesRegex(RuntimeError, '仍有 PUBG 进程'):
            def confirm():
                clock.return_value = 60  # 用户考虑的时间不占用进程退出的 30 秒。
                return True
            def wait(timeout):
                clock.side_effect = [89.875, 90]
            self.session.confirm_exit = confirm
            self.proc.wait.side_effect = wait
            self.session.finish()
        self.proc.wait.assert_called_once_with(timeout=30)
        sleep.assert_called_once_with(.125)
        self.close.assert_called_once_with(81, win32con.WM_CLOSE, 0, 0)
        self.assertEqual(self.path.read_bytes(), b'other game')
        self.assertEqual(self.session.backup.read_bytes(), self.original)

    def test_cancelled_f10_does_not_launch_session(self):
        app = DashboardApp.__new__(DashboardApp)
        app.controller = Mock(running=False)
        with patch('main.AutoGameSession') as session:
            app._run_auto_session()
        session.assert_not_called()

    def test_f10_starts_session_without_review(self):
        app = DashboardApp.__new__(DashboardApp)
        app._confirm_game_exit = self.confirm
        bot = app.controller = Mock(running=True)
        with patch('main.AutoGameSession') as session:
            active = session.return_value
            active.begin.side_effect = lambda: self.assertIs(active.confirm_exit, self.confirm)
            app._run_auto_session()
        bot.review_damage.assert_not_called()
        bot.run.assert_called_once_with()
        session.return_value.begin.assert_called_once_with()
        session.return_value.finish.assert_called_once_with()

    def test_worker_exception_still_releases_input_before_session_cleanup(self):
        app = DashboardApp.__new__(DashboardApp)
        app._confirm_game_exit = self.confirm
        bot = app.controller = Mock(running=True)
        bot.run.side_effect = RuntimeError('error')
        with patch('main.AutoGameSession') as session:
            session.return_value.finish.side_effect = lambda: bot.request_stop.assert_called_once()
            with redirect_stderr(StringIO()) as log, self.assertRaises(RuntimeError) as caught:
                app._run_auto_session()
            self.assertIs(caught.exception, bot.run.side_effect)
            self.assertIn('RuntimeError: error', log.getvalue())
            session.return_value.begin.assert_called_once()
            session.return_value.finish.assert_called_once()
        self.assertIsNone(bot.game_session)


class SessionLoggingTests(unittest.TestCase):
    def test_action_traceback_reaches_worker_log_once_before_finish(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch('main.Config.ROOT_DIR', root))

        def failing_action(private_value='not-for-the-log'):
            raise ValueError('动作失败')

        for cleanup_error in (None, RuntimeError('清理失败'), ProfileRecoveryError('恢复失败')):
            with self.subTest(cleanup=cleanup_error), patch('main.AutoGameSession') as factory, \
                    patch('main.threading.Thread') as thread, patch('core.screen_ocr.close_ocr'):
                app = Mock(closing=False, started_at=0, worker=None, strategy=StrategySettings(),
                           log_queue=Queue(), events=Queue(), _pending_restores={},
                           _recovery_path=None, _pubg_path_var=None)
                app.password_var.get.return_value = ''
                app.run_mode_var.get.return_value = 'test'
                session = factory.return_value
                before_finish = []

                def finish():
                    before_finish.extend(app.log_queue.queue)
                    session.confirm_exit()
                    if cleanup_error:
                        raise cleanup_error

                session.finish.side_effect = finish
                DashboardApp._launch_worker(app, '靶场测试',
                                            lambda: DashboardApp._run_game_session(app, failing_action, training=True))
                thread.call_args.kwargs['target']()  # 同步执行工作线程，不启动焦点监控。
                while not app.events.empty():
                    app.events.get_nowait()()

                early = '\n'.join(before_finish)
                self.assertIn('Traceback (most recent call last)', early)
                self.assertIn('in failing_action', early)
                text = max((root / 'logs' / 'matches').glob('*.log')).read_text(encoding='utf8')
                self.assertIn('异常中断（ValueError）', text)
                self.assertNotIn('not-for-the-log', text)
                self.assertIn('ValueError: 动作失败', early)
                log = '\n'.join(app.log_queue.queue)
                self.assertNotIn('not-for-the-log', log)
                self.assertEqual(log.count('ValueError: 动作失败'), 1)
                app._run_finished.assert_called_once_with(True, None)
                if cleanup_error:
                    self.assertIn(str(cleanup_error), log)
                if isinstance(cleanup_error, ProfileRecoveryError):
                    app._show_recovery_notice.assert_called_once_with(None, str(cleanup_error))
                    self.assertIs(app._pending_restores[session.path], session)

"""模拟进程和临时 INI，不访问或关闭真实游戏。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import psutil
import win32con

from core.pubg_settings import AutoGameSession, fixed_config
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
        self.enterContext(patch('win32gui.IsWindow', return_value=True))
        self.close = self.enterContext(patch('win32gui.PostMessage'))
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
        active.finish()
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

    def test_unattached_running_game_preserves_backup(self):
        self.running.return_value = True
        with self.assertRaises(RuntimeError):
            self.session.finish()
        self.assertEqual(self.session.backup.read_bytes(), self.original)
        self.close.assert_not_called()

    def test_f8_cancellation_uses_same_profile_and_cleanup(self):
        app = DashboardApp.__new__(DashboardApp)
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
        self.running.return_value = True
        with self.assertRaisesRegex(RuntimeError, '仍有 PUBG'):
            self.session.finish()
        self.close.assert_not_called()
        self.assertEqual(self.session.backup.read_bytes(), self.original)

    def test_corrupted_backup_and_concurrent_edit_are_not_restored(self):
        self.path.write_bytes(b'concurrent edit')
        with self.assertRaisesRegex(RuntimeError, '其他程序修改'):
            self.session.finish()
        self.session.backup.write_bytes(b'[Other]\nCultureName=en-US')
        with self.assertRaisesRegex(RuntimeError, '备份内容'):
            self.session.finish()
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
        self.path.write_bytes(b'changed')
        def on_wait(timeout):
            self.assertEqual(self.path.read_bytes(), b'changed')
            self.close.assert_called_once_with(81, win32con.WM_CLOSE, 0, 0)
        self.proc.wait.side_effect = on_wait
        self.session.finish()
        self.proc.wait.assert_called_once_with(timeout=30)
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertEqual(self.old.read_bytes(), b'manual')
        self.assertFalse(self.session.backup.exists())

    def test_different_window_owner_is_never_closed(self):
        self.session.attach(81)
        self.window.return_value = (11, 999)
        with self.assertRaises(RuntimeError):
            self.session.finish()
        self.close.assert_not_called()
        self.assertEqual(self.session.backup.read_bytes(), self.original)

    def test_pending_backup_cannot_be_overwritten_or_restored_while_running(self):
        self.session.attach(81)
        self.path.write_bytes(b'new')
        self.proc.wait.side_effect = psutil.TimeoutExpired(30)
        with self.assertRaises(RuntimeError):
            self.session.finish()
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
        self.session.finish()
        self.close.assert_not_called()
        self.assertFalse(self.session.backup.exists())

    def test_another_running_game_blocks_restore(self):
        self.session.attach(81)
        self.running.return_value = True
        self.path.write_bytes(b'other game')
        with self.assertRaises(RuntimeError):
            self.session.finish()
        self.assertEqual(self.path.read_bytes(), b'other game')
        self.assertTrue(self.session.backup.exists())

    def test_blocked_damage_group_does_not_launch_or_close_pubg(self):
        app = DashboardApp.__new__(DashboardApp)
        bot = app.controller = Mock(running=True)
        bot.damage_gate.state.blocked = True

        with patch('main.AutoGameSession') as session:
            app._run_auto_session()

        bot.review_damage.assert_called_once_with(resume=True)
        session.assert_not_called()
        bot.run.assert_not_called()
        bot.request_stop.assert_not_called()

    def test_f10_reviews_locked_group_before_starting_session(self):
        app = DashboardApp.__new__(DashboardApp)
        bot = app.controller = Mock(running=True)
        bot.damage_gate.state.blocked = True
        with patch('main.AutoGameSession') as session:
            def review(*, resume):
                self.assertTrue(resume)
                session.assert_not_called()
                bot.damage_gate.state.blocked = False
                return True
            bot.review_damage.side_effect = review
            app._run_auto_session()
        bot.run.assert_called_once_with()
        session.return_value.begin.assert_called_once_with()
        session.return_value.finish.assert_called_once_with()

    def test_worker_exception_still_releases_input_before_session_cleanup(self):
        app = DashboardApp.__new__(DashboardApp)
        bot = app.controller = Mock(running=True)
        bot.run.side_effect = RuntimeError('error')
        with patch('main.AutoGameSession') as session:
            session.return_value.finish.side_effect = lambda: bot.request_stop.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, 'error'):
                app._run_auto_session()
            session.return_value.begin.assert_called_once()
            session.return_value.finish.assert_called_once()
        self.assertIsNone(bot.game_session)

"""模拟进程和临时 INI，不访问或关闭真实游戏。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import psutil
import win32con

from core.pubg_settings import AutoGameSession
from main import DashboardApp


class AutoGameSessionTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / 'GameUserSettings.ini'
        self.original = b'\xef\xbb\xbf[Game]\r\nResolutionSizeX=2560\r\nScreenScale=93.0\r\n'
        self.path.write_bytes(self.original)
        self.old = self.path.with_suffix('.ini.codex-backup')
        self.old.write_bytes(b'manual')
        self.enterContext(patch('builtins.print'))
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

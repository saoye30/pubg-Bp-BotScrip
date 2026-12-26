"""在隐藏的 Tk 窗口中操作实际控件，不初始化游戏控制器，也不读写本机设置。"""
import tkinter as tk
from tkinter import ttk
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4
from unittest.mock import Mock, patch

from core.strategy import StrategySettings
from core.task_plan import TaskPlan, apply_profile, load_plan, save_plan
from main import DashboardApp, create_root


def children(parent):
    for child in parent.winfo_children():
        yield child
        yield from children(child)


class TkStartupTests(unittest.TestCase):
    def setUp(self):
        # Use a real Windows mutex without conflicting with a running dashboard.
        self.enterContext(patch('main._DASHBOARD_MUTEX', rf'Local\PubgBpTest-{uuid4()}'))

    def test_duplicate_launch_is_ignored_until_dashboard_exits(self):
        from main import main
        first, reopened = Mock(), Mock()
        first.mainloop.side_effect = main
        with patch('main.create_root', side_effect=[first, reopened]) as factory, \
                patch('main.DashboardApp') as app:
            main()
            factory.assert_called_once_with()
            app.assert_called_once_with(first)
            main()
            reopened.mainloop.assert_called_once_with()

    def test_retry_only_script_read_errors_and_propagate_persistent_failure(self):
        ready = object()
        for message in ("Can't find a usable init.tcl", "Can't find a usable tk.tcl",
                        'couldn\'t read file "tcl8.6/auto.tcl"'):
            with self.subTest(message=message), patch('main.time.sleep'), patch('gc.collect'), \
                    patch('main.tk.Tk', side_effect=[tk.TclError(message), ready]) as factory:
                self.assertIs(create_root(), ready)
                self.assertEqual(factory.call_count, 2)
        with patch('main.time.sleep'), patch('gc.collect'), \
                patch('main.tk.Tk', side_effect=tk.TclError("Can't find a usable tk.tcl")) as factory:
            with self.assertRaisesRegex(tk.TclError, 'tk.tcl'):
                create_root()
            self.assertEqual(factory.call_count, 2)

    def test_other_tk_errors_are_not_retried(self):
        with patch('main.tk.Tk', side_effect=tk.TclError('no display')) as factory:
            with self.assertRaisesRegex(tk.TclError, 'no display'):
                create_root()
            factory.assert_called_once_with()

    def test_failed_startup_does_not_depend_on_a_tk_error_dialog(self):
        from main import main
        with patch('main.create_root', side_effect=tk.TclError('missing tk.tcl')), \
                patch('main.ctypes.windll.user32.MessageBoxW') as dialog, patch('main.DashboardApp') as app:
            with self.assertRaises(tk.TclError):
                main()
            dialog.assert_called_once()
            app.assert_not_called()
        with patch('main.create_root') as factory, patch('main.DashboardApp'):
            main()
            factory.return_value.mainloop.assert_called_once_with()


class DashboardSettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Keep one interpreter, as in production. A broken Tk install must fail the suite.
        cls.interpreter = create_root()
        cls.interpreter.withdraw()
        cls.addClassCleanup(cls.interpreter.destroy)

    def setUp(self):
        root = tk.Toplevel(self.interpreter)
        root.withdraw()
        self.addCleanup(root.destroy)
        # The tests drive callbacks explicitly; never leave timers on the shared interpreter.
        self.enterContext(patch.object(root, 'after'))
        points = [dict(map=name, point_type='house' if name == '萨诺' else 'bp',
                       point_id=1, x=600+i, y=320, priority=0)
                  for i, name in enumerate(('艾伦格', '米拉玛', '荣都', '萨诺', '泰戈', '维寒迪'))]
        with patch.object(DashboardApp, '_start_initialize'), patch.object(DashboardApp, '_poll_hotkeys'), \
                patch('main.load_plan', return_value=(TaskPlan(profile='泰戈 · BP'), points)), \
                patch('main.load_strategy', return_value=StrategySettings()):
            self.app = DashboardApp(root)
            self.app.open_details()
        self.options = {w.cget('text'): w for w in children(self.app.details_page)
                        if isinstance(w, tk.Checkbutton)}

    def test_match_log_folder_button_opens_local_directory_without_starting_task(self):
        app = self.app
        with TemporaryDirectory() as folder, patch('main.Config.ROOT_DIR', Path(folder)), \
                patch('main.os.startfile') as launch, patch.object(app, '_launch_worker') as worker:
            app.open_settings()
            button, = [w for w in children(app.settings_page)
                       if isinstance(w, tk.Button) and w.cget('text') == '对局日志']
            self.assertTrue(button.cget('image'))
            button.invoke()
            expected = Path(folder) / 'logs' / 'matches'
            self.assertTrue(expected.is_dir())
            launch.assert_called_once_with(str(expected))
            worker.assert_not_called()

    def test_password_control_saves_and_clears_without_saving_unrelated_drafts(self):
        app = self.app
        app._set_buttons(True)
        app._detail_vars['daily_supply_time'].set('21:40')
        self.assertEqual(app.password_entry.cget('show'), '*')
        app.password_entry.insert(0, '001234')
        with patch('main.save_strategy') as save, patch.object(app, '_append_log') as log:
            app.password_save.invoke()
            self.assertEqual(save.call_args.args[0].secondary_password, '001234')
            self.assertNotEqual(save.call_args.args[0].daily_supply_time, '21:40')
            self.assertEqual(app._collect_details().secondary_password, '001234')
            app.password_clear.invoke()
            self.assertEqual(app.password_var.get(), '')
            self.assertEqual(save.call_args.args[0].secondary_password, '')
            self.assertNotIn('001234', str(log.call_args_list))

    def test_password_invalid_rejected_and_unsaved_value_used_for_task_only(self):
        app = self.app
        app.controller = Mock(running=True)
        with patch('main.save_strategy') as save, patch('main.threading.Thread') as thread, \
                patch.object(app, '_append_log') as log:
            app.password_var.set('1234A6')
            app.start_test()
            thread.assert_not_called()
            app.password_var.set('00123456')
            app.start_test()
            self.assertEqual(app.controller.secondary_password, '00123456')
            self.assertFalse(app.controller.password_attempted)
            self.assertEqual(app.password_entry.cget('state'), 'disabled')
            self.assertEqual(app.strategy.secondary_password, '')
            save.assert_not_called()
            self.assertNotIn('00123456', str(log.call_args_list))

    def test_bp_card_distinguishes_unknown_zero_and_confirmed_total(self):
        from core.damage import DamageState
        gate = SimpleNamespace(state=DamageState(total_matches=5))
        self.app.controller = SimpleNamespace(damage_gate=gate)
        with patch.object(self.app.root, 'after'):
            self.app.open_stats()
            self.assertEqual(self.app._stats_values[2].get(), '—')
            self.assertEqual(self.app._stats_values[3].get(), '—')
            gate.state = DamageState(total_matches=6, bp_matches=1, last_bp=0)
            self.app._refresh_stats_page()
            self.assertEqual(self.app._stats_values[2].get(), '0')
            self.assertIn('+0', self.app._bp_hint.get())
            gate.state = DamageState(total_matches=8, bp_matches=2, total_bp=1234,
                                     damage_matches=3, total_damage=1080, last_damage=0)
            self.app._refresh_stats_page()
            self.assertEqual(self.app._stats_values[2].get(), '1,234')
            self.assertIn('上局 BP：未确认', self.app._bp_hint.get())
            self.assertIn('2 / 8', self.app._bp_hint.get())
            self.assertEqual(self.app._stats_values[3].get(), '1,080')
            self.assertIn('上局伤害：0', self.app._damage_hint.get())
            self.assertIn('3 / 8', self.app._damage_hint.get())
            self.app._refresh_damage()
            self.assertIn('1,080', self.app.damage_var.get())

    def test_navigation_buttons_keep_icons_and_labels_in_both_themes(self):
        app = self.app
        app.open_plan()
        home = next(w for w in children(app.plan_page) if isinstance(w, tk.Button)
                    and w.cget('text') == '返回控制台')
        for _ in range(2):
            for btn, label in ((app.recovery_button, '处理备份'), (home, '返回控制台')):
                self.assertEqual(btn.cget('text'), label)
                self.assertEqual(str(btn.cget('compound')), 'left')
                self.assertGreater(btn.tk.call('image', 'width', btn.cget('image')), 0)
                self.assertNotEqual(btn.cget('fg'), btn.cget('bg'))
                self.assertNotEqual(btn.cget('activeforeground'), btn.cget('activebackground'))
            app.toggle_theme()
        with patch('main.save_plan') as save:
            home.invoke()
            save.assert_not_called()
        self.assertEqual(app.main_tabs.select(), str(app.home_page))

    def test_game_exit_prompt_is_topmost_and_only_ok_confirms_even_when_closing(self):
        import win32con
        app = self.app
        with patch('main.ctypes.windll.user32.MessageBoxW') as prompt:
            for app.closing in (False, True):
                for result in (win32con.IDCANCEL, 0, win32con.IDOK):
                    prompt.return_value = result
                    self.assertIs(app._confirm_game_exit(), result == win32con.IDOK)
                    _, message, title, flags = prompt.call_args.args
                    self.assertIn('退出 PUBG', title)
                    self.assertIn('取消', message)
                    self.assertTrue(flags & win32con.MB_TOPMOST)
                    self.assertEqual(flags & win32con.MB_TYPEMASK, win32con.MB_OKCANCEL)
                    self.assertEqual(flags & win32con.MB_DEFMASK, win32con.MB_DEFBUTTON2)

    def test_cancelled_exit_pins_recovery_notice_without_masking_task_error(self):
        from core.pubg_settings import GameExitCancelled
        app = self.app
        app.controller = Mock(running=True)
        with patch('main.AutoGameSession') as factory, patch('builtins.print'):
            session = factory.return_value
            session.path = Path('selected') / 'GameUserSettings.ini'
            session.finish.side_effect = GameExitCancelled('未确认退出 PUBG，已保留配置备份。')
            with self.assertRaisesRegex(RuntimeError, '任务异常'):
                app._run_game_session(Mock(side_effect=RuntimeError('任务异常')))
        app._drain_logs()
        self.assertIs(app._pending_restores[session.path], session)
        self.assertEqual(app.recovery_banner.winfo_manager(), 'pack')
        self.assertIn('未确认退出 PUBG', app.recovery_label.cget('text'))

    def test_running_game_config_notice_is_pinned_until_retry_for_both_modes(self):
        from core.damage import DamageState
        from core.pubg_settings import fixed_config
        app = self.app
        app.controller = Mock()
        app.controller.damage_gate.state = DamageState()
        path = Path(self.enterContext(TemporaryDirectory())) / 'GameUserSettings.ini'
        original = b'[/Script/TslGame.TslGameUserSettings]\nResolutionSizeX=2560\n'
        path.write_bytes(original)
        app._pubg_path_var = tk.StringVar(app.root, value=str(path))
        self.enterContext(patch('core.screen_ocr.close_ocr'))
        self.enterContext(patch('core.pubg_settings.game_running', return_value=True))
        self.enterContext(patch('core.pubg_settings.display_size', return_value=(1920, 1080)))

        def run(start):
            start()
            app.worker.join(timeout=5)
            self.assertFalse(app.worker.is_alive())
            app._drain_logs()

        for start in (app.start_test, app.start_auto):
            run(start)
            widgets = app.root.pack_slaves()
            self.assertLess(widgets.index(app.startup_notice), widgets.index(app.main_tabs))
            self.assertIn('请先完全退出 PUBG 再启动任务，运行中的游戏无法加载固定配置。',
                          app.startup_notice.cget('text'))
            self.assertFalse(app.recovery_banner.winfo_manager())
            self.assertEqual(path.read_bytes(), original)
        self.assertNotIn('Traceback', app.log_text.get('1.0', 'end'))
        app.controller.run.assert_not_called()
        path.write_bytes(fixed_config(original, (1920, 1080)))
        run(app.start_auto)
        app.controller.run.assert_called_once_with()
        self.assertFalse(app.startup_notice.winfo_manager())

    def test_recovery_notice_survives_log_rotation_and_opens_the_affected_profile(self):
        from core.pubg_settings import AutoGameSession
        app = self.app
        self.assertFalse(app.recovery_banner.winfo_manager())
        with TemporaryDirectory() as folder, \
                patch('main.messagebox.askyesno', return_value=False) as confirm, \
                patch('main.messagebox.showerror') as error, patch('core.pubg_settings.game_running', return_value=False):
            path = Path(folder) / 'GameUserSettings.ini'
            backup = path.with_suffix('.ini.afk-backup')
            original = b'[/Script/TslGame.TslGameUserSettings]\nResolutionSizeX=2560\n'
            edited = original + b'; user changed this file\n'
            path.write_bytes(edited)
            backup.write_bytes(original)
            app._recover_settings(AutoGameSession(path), '启动检查')
            self.assertIn('与临时配置不一致', app.recovery_label.cget('text'))
            self.assertIn(str(backup), app.log_text.get('1.0', 'end'))
            app._set_status('已就绪', '启动完成', app.GREEN)
            app.toggle_theme()
            for i in range(650):
                app._append_log(str(i))
            self.assertNotIn('未自动恢复', app.log_text.get('1.0', 'end'))
            widgets = app.root.pack_slaves()
            self.assertLess(widgets.index(app.recovery_banner), widgets.index(app.main_tabs))
            with patch('main.locate_settings', side_effect=lambda selected: Path(selected) if selected else None):
                app.recovery_button.invoke()
            self.assertEqual(app.main_tabs.select(), str(app.settings_page))
            self.assertEqual(app.settings_tabs.select(), str(app.pubg_page))
            self.assertEqual(app._pubg_path_var.get(), str(path))
            confirm.assert_not_called()
            buttons = {w.cget('text'): w for w in children(app.pubg_page) if isinstance(w, tk.Button)}
            buttons['恢复任务备份'].invoke()  # 取消操作不应让提醒消失。
            self.assertEqual(app.recovery_banner.winfo_manager(), 'pack')
            self.assertEqual(path.read_bytes(), edited)
            self.assertEqual(backup.read_bytes(), original)
            confirm.return_value = True
            buttons['归档旧备份'].invoke()
            self.assertFalse(app.recovery_banner.winfo_manager())
            self.assertEqual(path.read_bytes(), edited)
            self.assertFalse(backup.exists())
            error.assert_not_called()

    def test_recovery_notice_clears_only_for_the_matching_profile(self):
        app = self.app
        path = Path('selected') / 'GameUserSettings.ini'
        app._show_recovery_notice(path, 'PUBG 仍在运行。')
        app._clear_recovery_notice(Path('other') / path.name)
        self.assertEqual(app.recovery_banner.winfo_manager(), 'pack')
        app._show_recovery_notice(path, '无法确认设置。')
        self.assertEqual(app.root.pack_slaves().count(app.recovery_banner), 1)
        self.assertIn('无法确认设置', app.recovery_label.cget('text'))
        app._clear_recovery_notice(path)
        self.assertFalse(app.recovery_banner.winfo_manager())

    def test_fixed_display_profile_is_read_only_in_settings(self):
        with patch('main.locate_settings', return_value=None), patch('main.AutoGameSession') as session:
            self.app.open_settings()
            session.assert_not_called()
        labels = [w.cget('text') for w in children(self.app.settings_page) if isinstance(w, tk.Label)]
        self.assertIn('简体中文 · 色盲模式关闭 · 大厅和游戏内上限 60 FPS · 默认键位', labels)
        self.assertTrue(any('1920×1080' in label and '100%' in label and '无边框' in label and '窗口化' in label
                            for label in labels))
        buttons = [w.cget('text') for w in children(self.app.settings_page) if isinstance(w, tk.Button)]
        self.assertNotIn('应用渲染比例', buttons)
        self.assertFalse(any('1080p' in title or '2K+' in title for title in buttons))

    def test_read_current_pubg_profile_shows_file_settings_without_starting_session(self):
        app = self.app
        path = Path(self.enterContext(TemporaryDirectory())) / 'GameUserSettings.ini'
        original = (
            b'[/Script/TslGame.TslGameUserSettings]\n'
            b'ResolutionSizeX=2560\nResolutionSizeY=1440\n'
            b'LobbyFrameRateLimitType=Fixed_60\n'
            b'InGameFrameRateLimitType=Customizable\nInGameCustomFrameRateLimit=144.000000\n'
            b'CultureName=zh-CN\nColorBlindType=0\n'
            b'CustomInputSettins=(ActionKeyList=((ActionName="Sprint",Keys=((Key=G),()))),'
            b'AxisKeyList=(),bHasKeySettingsChanged=True)\n'
        )
        path.write_bytes(original)
        with patch('main.locate_settings', side_effect=lambda selected: Path(selected) if selected else None), \
                patch('main.AutoGameSession') as session:
            app.open_settings()
            app.settings_tabs.select(app.pubg_page)
            app._pubg_path_var.set(str(path))
            buttons = {w.cget('text'): w for w in children(app.pubg_page) if isinstance(w, tk.Button)}
            buttons['读取当前'].invoke()
            session.assert_not_called()
        self.assertEqual(path.read_bytes(), original)
        current = '\n'.join(w.cget('text') for w in children(app.pubg_page)
                            if isinstance(w, tk.Label) and w.cget('textvariable'))
        for text in ('当前文件（只读）', '2560×1440', '大厅 60 FPS', '对局 144 FPS',
                     '简体中文', '键位：自定义', '色盲模式：关闭'):
            with self.subTest(text=text):
                self.assertIn(text, current)

    def test_manual_backup_is_explicit_and_can_replace_an_uncertain_task_profile(self):
        app = self.app
        path = Path(self.enterContext(TemporaryDirectory())) / 'GameUserSettings.ini'
        manual = path.with_suffix('.ini.manual-backup')
        pending = path.with_suffix('.ini.afk-backup')
        original = b'[/Script/TslGame.TslGameUserSettings]\nResolutionSizeX=2560\nCustomInputSettins=(ActionKeyList=((Key=G)))\n'
        path.write_bytes(original)
        self.enterContext(patch('core.pubg_settings.game_running', return_value=False))
        confirm = self.enterContext(patch('main.messagebox.askyesno', return_value=False))
        error = self.enterContext(patch('main.messagebox.showerror'))
        with patch('main.locate_settings', return_value=path):
            app.open_settings()
            self.assertNotIn('快捷键', [app.settings_tabs.tab(tab, 'text') for tab in app.settings_tabs.tabs()])
            buttons = {w.cget('text'): w for w in children(app.pubg_page) if isinstance(w, tk.Button)}
            self.assertFalse(manual.exists())
            buttons['手动备份'].invoke()
            self.assertEqual(manual.read_bytes(), original)
            edited = original.replace(b'Key=G', b'Key=J')
            path.write_bytes(edited)
            buttons['手动备份'].invoke()  # 取消覆盖已有手动备份
            self.assertEqual(manual.read_bytes(), original)
            pending.write_bytes(original.replace(b'Key=G', b'Key=K'))
            app._show_recovery_notice(path, '有未恢复的任务备份。')
            buttons['恢复手动备份'].invoke()
            self.assertTrue(pending.exists())
            self.assertEqual(path.read_bytes(), edited)
            confirm.return_value = True
            buttons['恢复手动备份'].invoke()
            error.assert_not_called()
            self.assertFalse(app.recovery_banner.winfo_manager())
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(manual.read_bytes(), original)
            self.assertFalse(pending.exists())
            self.assertEqual([p.read_bytes() for p in path.parent.glob('*.afk-backup')],
                             [original.replace(b'Key=G', b'Key=K')])

    def test_cannot_launch_with_unreleased_input(self):
        app = self.app
        app.controller = Mock()
        app.controller.ensure_keys_released.side_effect = RuntimeError('release failed')
        with patch('main.threading.Thread') as thread:
            app.start_test()
            thread.assert_not_called()
        self.assertFalse(app.started_at)
        self.assertIn('按键释放失败', app.log_text.get('1.0', 'end'))

    def test_mode_selection_and_fallback_follow_last_click(self):
        for mode in ('街机模式', '竞技模式', '竞技模式', '普通模式'):
            self.options[mode].invoke()
            self.assertEqual(self.app._collect_details().mode_label, mode)
        self.options['强制补点'].invoke()
        self.assertEqual(self.app._collect_details().resource_fallback_mode, 'force_next')
        self.options['空包补点'].invoke()
        self.assertEqual(self.app._collect_details().resource_fallback_mode, 'empty_only')
        self.assertFalse(self.app._collect_details().force_resource_fallback)

    def test_team_lock_and_reset_preserve_planned_map(self):
        retired = {'team_mode', 'team_is_leader', 'pickup_mode', 'no_experience_point_action',
                   'region', 'look_at_sky', 'jump_mode', 'keep_items_mode'}
        self.assertTrue(retired.isdisjoint(self.app._detail_vars))
        self.assertTrue({'组队', '我是队长'}.isdisjoint(self.options))
        self.app._detail_vars['team_play_mode'].set('单双模式')
        self.assertEqual(self.app._collect_details().team_play_mode, '单双模式')
        for mode in ('竞技模式', '街机模式'):
            self.options[mode].invoke()
            self.assertTrue(self.app._team_choice.instate(['disabled']))
            self.assertEqual(self.app._collect_details().team_play_mode, '单四模式')
        self.app._reset_details()
        self.assertTrue(self.app._team_choice.instate(['readonly', '!disabled']))
        self.assertEqual(self.app._collect_details(), StrategySettings(map_name='泰戈'))

    def test_map_selection_saves_plan_and_loads_only_selected_points(self):
        app = self.app
        combo = app._map_choice
        self.assertTrue(combo.instate(['readonly', '!disabled']))
        self.assertEqual(tuple(combo['values']), ('艾伦格', '米拉玛', '荣都', '萨诺', '泰戈', '维寒迪'))
        self.assertIn('萨诺', app._map_summary.cget('text'))
        combo.current(1)
        app.open_details()
        with TemporaryDirectory() as tmp, patch('main.save_strategy') as save_settings, \
                patch('core.task_plan.REFERENCE', Path(tmp) / 'missing'):
            path = Path(tmp) / 'test-plan.json'
            with patch('main.save_plan', side_effect=lambda plan, rows: save_plan(plan, rows, path)):
                self.assertTrue(app.save_details())
            plan, points = load_plan(path)
            self.assertEqual(plan.profile, '米拉玛 · BP')
            self.assertEqual(save_settings.call_args.args[0].map_name, '米拉玛')
            self.assertIn('米拉玛  |  1 个点位', app.plan_hint.get())
            bot = SimpleNamespace()
            apply_profile(bot, points, plan.profile)
            self.assertEqual([t['x'] for t in bot.target_points], [181])

    def test_plan_and_details_share_map_in_both_directions(self):
        app = self.app
        app.open_plan()
        picker = next(w for w in children(app.plan_page) if isinstance(w, ttk.Combobox))
        self.assertEqual(picker['values'], app._map_choice['values'])
        app._map_choice.current(2)
        self.assertEqual(picker.get(), '荣都')
        picker.current(5)
        save = next(w for w in children(app.plan_page) if isinstance(w, tk.Button) and w.cget('text') == '保存设置')
        with patch('main.save_plan') as write:
            save.invoke()
            self.assertEqual(write.call_args.args[0].profile, '维寒迪 · BP')
        app.open_details()
        self.assertEqual(app._map_choice.get(), '维寒迪')
        self.assertEqual(app.strategy.map_name, '维寒迪')

    def test_training_save_does_not_commit_or_discard_bp_draft(self):
        app = self.app
        app._map_choice.current(1)
        app.run_mode_var.set('test')
        app._update_selected_mode()
        self.assertFalse(app._auto_details.winfo_manager())
        self.assertEqual(app._training_details.winfo_manager(), 'pack')
        app._training_area_combo.set('城镇房区')
        with patch('main.save_plan') as write, patch('main.save_strategy'):
            self.assertTrue(app.save_details())
            write.assert_not_called()
        self.assertEqual(app.plan.profile, '泰戈 · BP')
        self.assertEqual(app.strategy.training_area, '城镇房区')
        app.run_mode_var.set('auto')
        app._update_selected_mode()
        self.assertEqual(app._map_choice.get(), '米拉玛')
        self.assertFalse(app._training_details.winfo_manager())
        self.assertEqual(app._collect_details().training_area, '城镇房区')

    def test_failed_plan_write_keeps_previous_map(self):
        app = self.app
        app._map_choice.current(1)
        with patch('main.save_plan', side_effect=OSError('只读')), patch('main.save_strategy') as write:
            self.assertFalse(app.save_details())
            self.assertEqual(write.call_args.args[0].map_name, '泰戈')
        self.assertEqual(app.plan.profile, '泰戈 · BP')
        self.assertIn('只读', app._detail_status.cget('text'))

    def test_both_save_bars_are_outside_scrolling_content(self):
        self.app.open_plan()
        self.app.root.update_idletasks()
        for page, title in ((self.app.details_page, '保存细节设置'), (self.app.plan_page, '保存设置')):
            save = next(w for w in children(page) if isinstance(w, tk.Button) and w.cget('text') == title)
            self.assertIs(save.master.master, page)
            self.assertEqual(save.master.grid_info()['row'], 1)
            self.assertTrue(any(isinstance(w, tk.Canvas) for w in page.winfo_children()))

    def test_f10_and_mode_selection_do_not_interrupt_or_queue_after_training(self):
        app = self.app
        app.controller = Mock(running=True)
        from core.damage import DamageState
        app.controller.damage_gate.state = DamageState()
        with patch('main.threading.Thread'):
            app.start_test()
        app.worker.is_alive.return_value = False
        with patch('main.ctypes.windll.user32') as user, patch('main.find_pubg_window', return_value=11), patch.object(app, '_launch_worker') as launch:
            user.GetForegroundWindow.return_value = 11
            for paused in (False, True):
                app.controller.is_paused = paused
                user.GetAsyncKeyState.return_value = 0
                app._poll_f10()
                user.GetAsyncKeyState.return_value = 0x8000
                app._poll_f10()
                app.run_mode_var.set('auto')
                app._update_selected_mode()
                self.assertEqual(app.start_btn.cget('state'), 'disabled')
                self.assertEqual(app.start_btn.cget('text'), '启动')
                app.start_btn.invoke()
            app.controller.request_stop.assert_not_called()
            app.stop_run()
            app._run_finished()
            launch.assert_not_called()
            self.assertFalse(app.stopping)
            self.assertEqual(app.start_btn.cget('state'), 'normal')
            user.GetAsyncKeyState.return_value = 0
            app._poll_f10()
            user.GetAsyncKeyState.return_value = 0x8000
            app._poll_f10()
            launch.assert_called_once_with('全自动挂机', app._run_auto_session)

    def test_f8_switches_detail_page_and_reports_only_training_settings(self):
        app = self.app
        app.controller = Mock()
        app.strategy = StrategySettings(training_area='城镇房区')
        app.solo_var.set(True)
        app.observe_var.set(False)
        with patch('main.threading.Thread'), patch.object(app, '_append_log') as log:
            app.start_test()
        self.assertEqual(app.run_mode_var.get(), 'test')
        self.assertFalse(app._auto_details.winfo_manager())
        self.assertEqual(app._training_details.winfo_manager(), 'pack')
        self.assertTrue(app.controller.solo_enabled)
        self.assertFalse(app.controller.observe_enabled)
        self.assertFalse(app.controller.landing_click)
        self.assertEqual(app.controller.match_log.label, '城镇房区 · 靶场测试')
        self.assertEqual(app._training_solo.cget('state'), 'disabled')
        text = ' '.join(c.args[0] for c in log.call_args_list)
        self.assertIn('靶场测试 · 训练岛目标 城镇房区', text)
        self.assertNotIn('进圈', text)
        self.assertNotIn('普通模式', text)

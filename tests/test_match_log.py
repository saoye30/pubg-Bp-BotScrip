"""每局独立记录，模拟游戏、确认框和输入；只写 pytest 临时目录。"""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from queue import Queue
from unittest.mock import Mock, patch

import pytest

from core.damage import DamageGate
from core.match_log import MatchLog
from core.strategy import StrategySettings
from logic.bot import PUBGSmartMarkerV9
from main import DashboardApp, _QueueWriter


def test_two_matches_retries_and_console_overflow(tmp_path):
    bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
    bot.damage_gate = DamageGate(tmp_path / 'history.json')
    log = bot.match_log = MatchLog(tmp_path, '测试地图', '普通模式')
    out = _QueueWriter(Queue(maxsize=1), log)
    with redirect_stdout(out):
        print('登录前不记录')
        for index in (1, 2):
            log.begin('发起匹配')
            log.begin('同局重试')
            bot.damage_gate.begin()
            print(f'落地阶段 {index}', end='\r')
            latest = max(tmp_path.glob('*.log'))
            assert f'落地阶段 {index}' in latest.read_text(encoding='utf8')
            bot.damage_gate.observe(index, bp=100 + index)
            assert bot._allow_match()
            print('大厅空档')
    files = sorted(tmp_path.glob('*.log'))
    assert len(files) == 2
    for index, path in enumerate(files, 1):
        text = path.read_text(encoding='utf8')
        assert '测试地图' in text and '普通模式' in text
        assert '登录前不记录' not in text and '大厅空档' not in text
        assert text.count('落地阶段') == 1 and f'落地阶段 {index}' in text
        assert f'本局 BP：+{100 + index}，伤害：{index}' in text
        assert '返回大厅' in text


def test_failure_logged_before_exit_and_sensitive_lines_omitted(tmp_path):
    app = DashboardApp.__new__(DashboardApp)
    bot = app.controller = Mock(running=True)
    log = bot.match_log = MatchLog(tmp_path, '测试地图', '普通模式')
    out = _QueueWriter(Queue(), log)

    def fail():
        log.begin('接管匹配队列')
        print('二级密码：123456')
        print('secondary_password=secret')
        print(r'C:\Users\private\Documents\GameUserSettings.ini')
        print('落地：准备切换视角')
        raise RuntimeError('切换视角失败')

    def check_cleanup():
        text = next(tmp_path.glob('*.log')).read_text(encoding='utf8')
        assert '落地：准备切换视角' in text and '异常中断' in text
        assert 'in fail' in text and text.count('RuntimeError: 切换视角失败') == 1
        assert '123456' not in text and 'secret' not in text and 'private' not in text
        print('不应写入对局的配置恢复消息')

    with patch('main.AutoGameSession') as factory, redirect_stdout(out), redirect_stderr(out):
        factory.return_value.finish.side_effect = check_cleanup
        with pytest.raises(RuntimeError, match='切换视角失败'):
            app._run_game_session(fail)
    assert '配置恢复消息' not in next(tmp_path.glob('*.log')).read_text(encoding='utf8')


def test_failed_log_directory_does_not_stop_task(tmp_path):
    invalid = tmp_path / 'not-a-folder'
    invalid.write_text('keep')
    log = MatchLog(invalid, '测试地图', '普通模式')
    q = Queue()
    with redirect_stdout(_QueueWriter(q, log)):
        log.begin('匹配')
        log.begin('重试')
        print('仍在运行')
        log.finish('任务停止')
    text = '\n'.join(q.queue)
    assert text.count('对局日志写入失败') == 1 and '仍在运行' in text
    assert invalid.read_text() == 'keep'


def test_all_modes_share_three_logs_across_restarts(tmp_path):
    manual = tmp_path / '20000101-100000-000000.log'
    manual.write_text('个人笔记', encoding='utf8')
    (tmp_path / '20000102-100000-000000.log').mkdir()
    other = tmp_path / 'backup.log'
    other.write_text('[10:00:00.000] 对局开始：手动备份', encoding='utf8')
    modes = ['普通模式', '竞技模式', '街机模式', '靶场测试', '普通模式']
    files = []
    for index, mode in enumerate(modes):
        with patch('core.match_log.datetime') as clock:
            clock.now.return_value = datetime(2026, 12, 26, 10, index)
            log = MatchLog(tmp_path, '测试区域', mode)
            log.begin('启动')
            files.append(tmp_path / f'{clock.now.return_value:%Y%m%d-%H%M%S-%f}.log')
            assert sorted(tmp_path.glob('2026*.log')) == files[-3:]
            assert mode in files[-1].read_text(encoding='utf8')
            log.finish('停止')
    assert manual.read_text(encoding='utf8') == '个人笔记'
    assert other.is_file()


def test_prune_error_keeps_current_log_writable(tmp_path, capsys):
    for day in range(1, 4):
        (tmp_path / f'2000010{day}-100000-000000.log').write_text(
            '[10:00:00.000] 对局开始：测试', encoding='utf8')
    log = MatchLog(tmp_path, '测试地图', '普通模式')
    with patch.object(Path, 'unlink', side_effect=PermissionError) as unlink:
        log.begin('发起匹配')
        unlink.assert_called_once()
    log.write('继续跳伞')
    log.finish('任务停止')
    assert '清理失败' in capsys.readouterr().out
    text = max(tmp_path.glob('*.log')).read_text(encoding='utf8')
    assert '继续跳伞' in text and '任务停止' in text


def test_f8_one_log_from_entry_until_before_session_cleanup(tmp_path):
    app = Mock(closing=False, started_at=0, worker=None, strategy=StrategySettings(training_area='城镇房区'),
               log_queue=Queue(), events=Queue(), _pending_restores={}, _recovery_path=None,
               _pubg_path_var=None, plan=Mock(map_name='正式地图'))
    app.password_var.get.return_value = ''
    app.run_mode_var.get.return_value = 'test'
    app._launch_worker = DashboardApp._launch_worker.__get__(app)
    app._run_game_session = DashboardApp._run_game_session.__get__(app)
    app.controller.bring_pubg_to_front.side_effect = lambda: print('检查游戏窗口') or True
    app.controller.start_auto_run.side_effect = lambda training: print('地面训练中')
    with patch('main.Config.ROOT_DIR', tmp_path), patch('main.AutoGameSession') as session, \
            patch('main.threading.Thread') as thread, patch('core.screen_ocr.close_ocr'):
        session.return_value.begin.side_effect = lambda: print('准备配置')
        session.return_value.finish.side_effect = lambda: print('恢复配置')
        DashboardApp.start_test(app)
        thread.call_args.kwargs['target']()
    path, = (tmp_path / 'logs' / 'matches').glob('*.log')
    text = path.read_text(encoding='utf8')
    assert '城镇房区 · 靶场测试' in text and '正式地图' not in text
    assert '检查游戏窗口' in text and '地面训练中' in text
    assert text.count('对局开始') == text.count('对局结束') == 1
    assert '准备配置' not in text and '恢复配置' not in text and '未返回大厅' not in text
    assert app.controller.match_log is None


@pytest.mark.parametrize('field, label', [
    ('normal_mode', '普通模式'), ('competitive_mode', '竞技模式'), ('arcade_mode', '街机模式'),
])
def test_f10_stop_finalizes_log_before_exit_prompt(tmp_path, field, label):
    strategy = StrategySettings().switcher(field, True)
    app = Mock(closing=False, started_at=0, worker=None, strategy=strategy,
               log_queue=Queue(), events=Queue(), _pending_restores={}, _recovery_path=None,
               _pubg_path_var=None, plan=Mock(map_name='测试地图'))
    app.password_var.get.return_value = ''
    app.run_mode_var.get.return_value = 'auto'
    app.controller.target_points = []

    def action():
        app.controller.match_log.begin('发起匹配')
        print('开始跳伞')
        DashboardApp.stop_run(app)

    def check_log():
        path, = (tmp_path / 'logs' / 'matches').glob('*.log')
        text = path.read_text(encoding='utf8')
        assert f'测试地图 · {label}' in text
        assert '开始跳伞' in text and '点击停止' in text and '任务停止，未返回大厅' in text
        assert '异常中断' not in text

    with patch('main.Config.ROOT_DIR', tmp_path), patch('main.AutoGameSession') as session, \
            patch('main.threading.Thread') as thread, patch('core.screen_ocr.close_ocr'), patch('main.apply_profile'):
        session.return_value.finish.side_effect = check_log
        DashboardApp._launch_worker(app, '全自动挂机', lambda: DashboardApp._run_game_session(app, action))
        thread.call_args.kwargs['target']()
        session.return_value.finish.assert_called_once()
        check_log()
        assert app.controller.match_log is None
        assert not any('Traceback' in line for line in app.log_queue.queue)

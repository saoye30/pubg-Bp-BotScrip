"""Read-only diagnostics and guarded edits for PUBG GameUserSettings.ini."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import tempfile


def candidate_paths(local_app_data: str | Path | None = None) -> tuple[Path, ...]:
    raw_base = local_app_data or os.environ.get('LOCALAPPDATA')
    if not raw_base:
        return ()
    base = Path(raw_base)
    return tuple(base / 'TslGame' / 'Saved' / 'Config' / folder / 'GameUserSettings.ini'
                 for folder in ('WindowsNoEditor', 'WindowsClient', 'Windows'))


def locate_settings(path: str | Path | None = None) -> Path | None:
    if path is not None:
        p = Path(path)
        return p if p.is_file() else None
    return next((p for p in candidate_paths() if p.is_file()), None)


def game_running() -> bool:
    try:
        import psutil
        return any((p.info.get('name') or '').casefold() == 'tslgame.exe'
                   for p in psutil.process_iter(['name']))
    except Exception as exc:
        raise RuntimeError(f'无法确认 PUBG 进程状态，为避免损坏配置已阻止写入：{exc}') from exc


def read_values(path: str | Path) -> dict[str, str]:
    text = Path(path).read_text(encoding='utf-8-sig', errors='replace')
    wanted = ('InGameCustomFrameRateLimit', 'ScreenScale', 'ResolutionSizeX', 'ResolutionSizeY', 'FullscreenMode')
    values = {}
    for key in wanted:
        found = re.findall(rf'(?m)^\s*{re.escape(key)}\s*=\s*([^\r\n;]+)', text)
        if found:
            values[key] = found[-1].strip()
    return values


def _replace_key(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf'(?m)^([ \t]*{re.escape(key)}[ \t]*=)[^\r\n]*')
    if pattern.search(text):
        return pattern.sub(lambda m: m.group(1) + value, text)
    section = re.escape('[/Script/TslGame.TslGameUserSettings]')
    match = re.search(rf'(?im)^{section}[ \t]*$', text)
    if not match:
        raise ValueError('配置缺少 TslGameUserSettings 区段；为避免写错位置，未修改文件。')
    end = re.search(r'(?m)^\[.*?\][ \t]*$', text[match.end():])
    insert_at = match.end() + (end.start() if end else len(text[match.end():]))
    return text[:insert_at].rstrip('\r\n') + f'\n{key}={value}\n' + text[insert_at:]


def apply_settings(path: str | Path, *, fps: int | None = None, scale: int | None = None,
                   preset: str | None = None, running: bool | None = None) -> Path:
    target = Path(path)
    if running if running is not None else game_running():
        raise RuntimeError('PUBG 正在运行；请完全退出游戏后再应用配置。')
    if fps is not None and (type(fps) is not int or not 30 <= fps <= 360):
        raise ValueError('游戏帧数必须为 30 至 360 的整数。')
    if scale is not None and (type(scale) is not int or not 50 <= scale <= 200):
        raise ValueError('渲染比例必须为 50 至 200 的整数。')
    if preset not in (None, '1080p_borderless', '1080p_windowed'):
        raise ValueError('未知配置模板。')
    text = target.read_text(encoding='utf-8-sig', errors='replace')
    if fps is not None:
        text = _replace_key(text, 'InGameCustomFrameRateLimit', f'{fps}.000000')
        text = _replace_key(text, 'InGameFrameRateLimitType', 'Customizable')
    if scale is not None:
        text = _replace_key(text, 'ScreenScale', f'{scale}.000000')
    if preset is not None:
        mode = '1' if preset == '1080p_borderless' else '2'
        for key, value in (('ResolutionSizeX', '1920'), ('ResolutionSizeY', '1080'),
                           ('LastUserConfirmedResolutionSizeX', '1920'),
                           ('LastUserConfirmedResolutionSizeY', '1080'),
                           ('FullscreenMode', mode), ('LastConfirmedFullscreenMode', '2'),
                           ('PreferredFullscreenMode', '1')):
            text = _replace_key(text, key, value)
    # Explicit opt-in only. Keep one timestamp-free backup beside the config before replacing it.
    backup = target.with_suffix(target.suffix + '.codex-backup')
    if not backup.exists():
        backup.write_bytes(target.read_bytes())
    fd, temp_name = tempfile.mkstemp(prefix='.pubg-settings-', suffix='.tmp', dir=target.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp_name, target)
    finally:
        Path(temp_name).unlink(missing_ok=True)
    return backup


class AutoGameSession:
    """一次 F10 对应一份原始 INI。只请求关闭本次绑定的游戏进程。"""
    def __init__(self, path=None):
        self.path = locate_settings(path)
        self.process = None
        self.backup = None

    def begin(self):
        if self.path is None:
            raise FileNotFoundError('未找到 PUBG GameUserSettings.ini，无法备份，未开始挂机。')
        path = self.path
        self.backup = path.with_suffix('.ini.afk-backup')
        if self.backup.exists():
            raise RuntimeError(f'存在未恢复的挂机备份，请退出 PUBG 并核对后恢复，不覆盖：{self.backup}')
        self.original = path.read_bytes()
        values = read_values(path)
        if not self.original or not values or path.read_bytes() != self.original:
            raise RuntimeError('PUBG 配置为空、不可识别或正在变化，未开始挂机。')
        # 先完整写入同目录的临时文件，再独占发布，绝不覆盖另一任务的备份。
        fd, name = tempfile.mkstemp(dir=path.parent, prefix='.pubg-afk-')
        try:
            with os.fdopen(fd, 'wb') as file:
                file.write(self.original)
                file.flush()
                os.fsync(file.fileno())
            os.link(name, self.backup)
        finally:
            Path(name).unlink(missing_ok=True)
        print('挂机准备：已备份当前配置，分辨率 {}×{}，窗口模式 {}，渲染比例 {}，帧率上限 {}。'.format(
            *(values.get(k, '未知') for k in ('ResolutionSizeX', 'ResolutionSizeY', 'FullscreenMode',
                                               'ScreenScale', 'InGameCustomFrameRateLimit'))))
        print(f'挂机备份：{self.backup}。任务结束将请求关闭本次 PUBG，进程退出后恢复。')

    def restore_pending(self):
        """手动恢复上次超时留下的备份，不能用于写入运行中的游戏。"""
        if self.path is None:
            raise FileNotFoundError('未找到 PUBG 配置。')
        backup = self.path.with_suffix('.ini.afk-backup')
        if not backup.is_file() or backup.is_symlink() or not read_values(backup):
            raise ValueError('未找到可用的挂机备份。')
        if game_running():
            raise RuntimeError('请先完全退出 PUBG，再恢复挂机备份。')
        os.replace(backup, self.path)

    def attach(self, hwnd):
        import psutil
        import win32process
        pid = win32process.GetWindowThreadProcessId(hwnd)[1]
        proc = psutil.Process(pid)
        if proc.name().casefold() != 'tslgame.exe' or (self.process is not None and proc != self.process):
            raise RuntimeError('当前游戏进程与挂机会话不一致，已停止。')
        self.process = proc
        self.hwnd = hwnd

    def _close_game(self):
        import psutil
        import win32con
        import win32gui
        import win32process
        proc = self.process
        if not proc.is_running():
            return
        if (not win32gui.IsWindow(self.hwnd) or win32process.GetWindowThreadProcessId(self.hwnd)[1] != proc.pid
                or proc.name().casefold() != 'tslgame.exe' or not proc.is_running()):
            raise RuntimeError('无法确认原游戏窗口，未关闭其他窗口。')
        print('挂机结束：已请求正常关闭 PUBG，等待进程退出（最多 30 秒）。')
        win32gui.PostMessage(self.hwnd, win32con.WM_CLOSE, 0, 0)
        try:
            proc.wait(timeout=30)
        except psutil.TimeoutExpired as exc:
            raise RuntimeError('PUBG 尚未退出，请确认游戏退出提示。') from exc

    def finish(self):
        try:
            if self.process is None:
                # 未接管游戏就取消启动，不关闭或改写其它会话。
                if self.path.read_bytes() == self.original == self.backup.read_bytes():
                    self.backup.unlink()
                    return
                raise RuntimeError('未接管游戏，配置已变化。')
            self._close_game()
            if self.backup.read_bytes() != self.original:
                raise RuntimeError('挂机备份内容已变化，拒绝还原。')
            if game_running():
                raise RuntimeError('仍有 PUBG 进程，禁止覆盖运行中的设置。')
            os.replace(self.backup, self.path)
            print('挂机结束：已恢复启动前的 PUBG 设置。')
        except Exception as exc:
            raise RuntimeError(f'{exc} 未恢复配置，备份保留在：{self.backup}') from exc

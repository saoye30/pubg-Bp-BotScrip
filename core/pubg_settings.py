"""Read-only diagnostics and guarded edits for PUBG GameUserSettings.ini."""
from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import re
import tempfile


FIXED_FPS = 60
FIXED_DESCRIPTION = f'简体中文 · 色盲模式关闭 · 大厅和游戏内上限 {FIXED_FPS} FPS'
_FIXED = {
    'CultureName': 'zh-CN',
    'ColorBlindType': '0',
    'LobbyFrameRateLimitType': f'Fixed_{FIXED_FPS}',
    'InGameFrameRateLimitType': 'Customizable',
    'InGameCustomFrameRateLimit': f'{FIXED_FPS}.000000',
    'FrameRateLimit': f'{FIXED_FPS}.000000',
    'bUseInGameSmoothedFrameRate': 'False',
}
_GAME_SECTION = '/script/tslgame.tslgameusersettings'


def fixed_config(original: bytes) -> bytes:
    """Patch only the PUBG user section; preserve BOM, unrelated bytes and line endings."""
    text = original.decode('utf-8-sig')
    if '\x00' in text:
        raise ValueError('不支持此配置编码，未修改文件。')
    lines = text.splitlines(keepends=True)
    headers = [(i, m[1].casefold()) for i, line in enumerate(lines)
               if (m := re.match(r'^\s*\[([^\]]+)\]', line))]
    starts = [i for i, name in headers if name == _GAME_SECTION]
    if len(starts) != 1:
        raise ValueError('PUBG 配置区段缺失或重复，未修改文件。')
    start = starts[0]
    end = next((i for i, _ in headers if i > start), len(lines))
    newline = '\r\n' if '\r\n' in text else '\n'
    keys = {key.casefold(): key for key in _FIXED}
    seen = set()
    for i in range(start + 1, end):
        match = re.fullmatch(r'([ \t]*([\w]+)[ \t]*=[ \t]*)([^;#\r\n]*?)([ \t]*(?:[;#][^\r\n]*)?)(\r?\n)?', lines[i])
        if not match or not (key := keys.get(match[2].casefold())):
            continue
        seen.add(key)
        value = match[3]
        expected = _FIXED[key]
        if value.casefold() == expected.casefold():
            continue
        if key in ('FrameRateLimit', 'InGameCustomFrameRateLimit') and re.fullmatch(
                rf'{FIXED_FPS}(?:\.0+)?', value):
            continue
        lines[i] = match[1] + expected + match[4] + (match[5] or '')
    missing = [f'{k}={v}{newline}' for k, v in _FIXED.items() if k not in seen]
    if missing:
        if not lines[end - 1].endswith('\n'):
            lines[end - 1] += newline
        lines[end:end] = missing
    encoding = 'utf-8-sig' if original.startswith(b'\xef\xbb\xbf') else 'utf-8'
    return ''.join(lines).encode(encoding)


def _stage_bytes(path, data):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.pubg-afk-')
    try:
        with os.fdopen(fd, 'wb') as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        return Path(name)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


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
    wanted = (*_FIXED, 'ScreenScale', 'ResolutionSizeX', 'ResolutionSizeY', 'FullscreenMode')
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
    backup_path = target.with_suffix('.ini.afk-backup')
    if backup_path.exists() or backup_path.is_symlink():
        raise RuntimeError('存在未恢复的任务备份，请先恢复再修改。')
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
    """F10 / F8 任务会话。仅关闭经窗口和进程双重核实的游戏。"""
    def __init__(self, path=None):
        self.path = locate_settings(path)
        self.process = None
        self.backup = None
        self.owns_backup = False
        self.already_running = False
        self.launched = False

    def _checked_path(self):
        path = self.path
        if path is None or path.name.casefold() != 'gameusersettings.ini' or path.is_symlink():
            raise FileNotFoundError('请选择有效的 PUBG GameUserSettings.ini，未启动任务。')
        return path

    def begin(self):
        path = self._checked_path()
        backup = path.with_suffix('.ini.afk-backup')
        if backup.exists() or backup.is_symlink():
            raise RuntimeError(f'存在未恢复的任务备份，请完全退出 PUBG 后在设置中恢复或归档：{backup}')
        original = path.read_bytes()
        prepared = fixed_config(original)
        if not read_values(path) or path.read_bytes() != original:
            raise RuntimeError('配置不可识别或正在变化，未启动任务。')
        self.already_running = game_running()
        if self.already_running and prepared != original:
            raise RuntimeError('请先完全退出 PUBG 再启动任务，运行中的游戏无法加载固定配置。')
        # If the game was already configured, there is no temporary change to undo.
        if self.already_running:
            print(f'PUBG 已运行，磁盘配置符合要求，未写入：{FIXED_DESCRIPTION}。')
            return
        self.original, self.prepared, self.backup = original, prepared, backup
        staged = _stage_bytes(path, original)
        try:
            os.link(staged, backup)  # Exclusive publication: never overwrite another session.
            self.owns_backup = True
        finally:
            staged.unlink(missing_ok=True)
        try:
            if backup.read_bytes() != original:
                raise RuntimeError('备份校验失败。')
            temporary = _stage_bytes(path, prepared)
            try:
                if game_running() or path.read_bytes() != original:
                    raise RuntimeError('游戏已启动或配置被其他程序修改，未覆盖设置。')
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
            if path.read_bytes() != prepared:
                raise RuntimeError('临时配置校验失败。')
            print(f'已备份配置至 {backup}，本次使用：{FIXED_DESCRIPTION}。')
        except BaseException:
            # A failed begin has no caller-side finish. Never replace a concurrent edit.
            if backup.read_bytes() == original:
                current = path.read_bytes()
                if current == original:
                    backup.unlink()
                    self.owns_backup = False
                elif current == prepared and not game_running():
                    os.replace(backup, path)
                    self.owns_backup = False
            raise

    def restore_pending(self):
        """手动恢复上次超时留下的备份，不能用于写入运行中的游戏。"""
        backup = self._checked_path().with_suffix('.ini.afk-backup')
        if not backup.is_file() or backup.is_symlink() or not read_values(backup):
            raise ValueError('未找到可用的任务备份。')
        fixed_config(backup.read_bytes())  # Validate the original section without changing its bytes.
        if game_running():
            raise RuntimeError('请先完全退出 PUBG，再恢复任务备份。')
        os.replace(backup, self.path)

    def archive_pending(self):
        """Explicitly keep current settings and retain the old backup under a unique name."""
        backup = self._checked_path().with_suffix('.ini.afk-backup')
        if not backup.is_file() or backup.is_symlink():
            raise FileNotFoundError('未找到任务备份。')
        if self.owns_backup or game_running():
            raise RuntimeError('请先停止任务并完全退出 PUBG，再归档任务备份。')
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        archive = backup.with_name(f'{backup.stem}.{stamp}.afk-backup')
        os.link(backup, archive)
        backup.unlink()
        return archive

    def attach(self, hwnd):
        import psutil
        import win32process
        pid = win32process.GetWindowThreadProcessId(hwnd)[1]
        proc = psutil.Process(pid)
        if proc.name().casefold() != 'tslgame.exe' or (self.process is not None and proc != self.process):
            raise RuntimeError('当前游戏进程与任务会话不一致，已停止。')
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
        print('任务结束：已请求正常关闭 PUBG，等待进程退出（最多 30 秒）。')
        win32gui.PostMessage(self.hwnd, win32con.WM_CLOSE, 0, 0)
        try:
            proc.wait(timeout=30)
        except psutil.TimeoutExpired as exc:
            raise RuntimeError('PUBG 尚未退出，请确认游戏退出提示。') from exc

    def finish(self):
        if not self.owns_backup:
            return
        try:
            if self.launched and self.process is not None:
                self._close_game()
            if game_running():
                raise RuntimeError('仍有 PUBG 进程，禁止覆盖运行中的设置。')
            if self.path.is_symlink():
                raise RuntimeError('配置路径已变更，拒绝还原。')
            if self.backup.is_symlink() or self.backup.read_bytes() != self.original:
                raise RuntimeError('任务备份内容已变化，拒绝还原。')
            if (not self.launched or self.process is None) and self.path.exists() and self.path.read_bytes() not in (self.prepared, self.original):
                raise RuntimeError('未接管游戏，配置被其他程序修改。')
            os.replace(self.backup, self.path)
            self.owns_backup = False
            print('任务结束：已恢复启动前的 PUBG 设置。')
        except Exception as exc:
            raise RuntimeError(f'{exc} 未恢复配置，备份保留在：{self.backup}') from exc

"""Read-only diagnostics and guarded edits for PUBG GameUserSettings.ini."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from datetime import datetime
from hashlib import sha256
import os
from pathlib import Path
import re
import tempfile
from time import monotonic, sleep


FIXED_FPS = 60
FIXED_SIZE = (1920, 1080)
FIXED_SCALE = '100.000000'
DISPLAY_DESCRIPTION = '1920×1080 · 渲染比例 100% · 同分辨率无边框，其他分辨率窗口化'
FIXED_DESCRIPTION = f'简体中文 · 色盲模式关闭 · 大厅和游戏内上限 {FIXED_FPS} FPS · 默认键位'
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
_ENGINE_SECTION = '/script/engine.gameusersettings'
# PUBG 的主键位字段拼作 Settins，旧配置也可能在 TslPersistantData 中嵌套 Settings。
_INPUT_FIELDS = ('CustomInputSettins', 'CustomInputSettings', 'TslPersistantData')
_INPUT_NAMES = {key.casefold() for key in _INPUT_FIELDS}
_INPUT_STRUCTS = _INPUT_NAMES - {'tslpersistantdata'}


def display_size(*, running=False) -> tuple[int, int]:
    """Use the game's monitor when available, otherwise the primary display, in physical pixels."""
    import win32api
    import win32con
    try:
        device = None
        if running:
            from core.display import find_pubg_window
            hwnd = find_pubg_window()
            if hwnd:
                monitor = win32api.MonitorFromWindow(hwnd, win32con.MONITOR_DEFAULTTONEAREST)
                device = win32api.GetMonitorInfo(monitor)['Device']
        mode = win32api.EnumDisplaySettings(device, win32con.ENUM_CURRENT_SETTINGS)
        if mode.PelsWidth <= 0 or mode.PelsHeight <= 0:
            raise ValueError('无效的屏幕尺寸')
        return mode.PelsWidth, mode.PelsHeight
    except (win32api.error, KeyError, ValueError) as exc:
        raise RuntimeError('无法检测显示器分辨率，未修改游戏配置。') from exc


def _display_values(size):
    width, height = map(str, FIXED_SIZE)
    mode = '1' if size == FIXED_SIZE else '2'  # UE: WindowedFullscreen / Windowed
    return {
        'ResolutionSizeX': width, 'ResolutionSizeY': height,
        'LastUserConfirmedResolutionSizeX': width, 'LastUserConfirmedResolutionSizeY': height,
        'FullscreenMode': mode, 'LastConfirmedFullscreenMode': mode,
        'PreferredFullscreenMode': '1',  # UE stores only the preferred fullscreen variant here.
    }


_HEADER = re.compile(r'^\s*\[([^\]]+)\]')
_SETTING = re.compile(r'([ \t]*([\w.]+)[ \t]*=[ \t]*)([^;#\r\n]*?)([ \t]*(?:[;#][^\r\n]*)?)(\r?\n)?')


# A key name can contain a literal # or ;. Only treat text after the struct as a comment.
_STRUCT_SETTING = re.compile(r'([ \t]*([\w.]+)[ \t]*=[ \t]*)(\(.*\))([ \t]*(?:[;#][^\r\n]*)?)(\r?\n)?')


def _read_setting(line):
    if line.partition('=')[0].strip().casefold() in _INPUT_NAMES:
        return _STRUCT_SETTING.fullmatch(line) or _SETTING.fullmatch(line)
    return _SETTING.fullmatch(line)


def _struct_fields(text):
    """按 UE 结构的最外层逗号分割；键名、引号内的逗号和括号不能截断按键列表。"""
    if not (text.startswith('(') and text.endswith(')')):
        raise ValueError('无法解析 PUBG 键位配置，未修改文件。')
    start, depth = 1, 0
    quoted = escaped = False
    for i in range(1, len(text)):
        char = text[i]
        if quoted:
            if not escaped and char == '"':
                quoted = False
            escaped = not escaped and char == '\\'
        elif char == '"':
            quoted = True
        elif char == '(':
            depth += 1
        elif char == ')' and depth:
            depth -= 1
        elif not depth and char in ',)':
            if char == ')' and i != len(text) - 1:
                raise ValueError('PUBG 键位配置括号不匹配，未修改文件。')
            name, sep, value = text[start:i].partition('=')
            if sep:
                yield name.strip().casefold(), i - len(value.lstrip()), i
            start = i + 1
    if start != len(text):
        raise ValueError('PUBG 键位配置不完整，未修改文件。')


def _key_overrides(container, text):
    """只定位非默认键位，不重写同一结构中的灵敏度等其他设置。"""
    if not text:
        return
    nested = container.casefold() == 'tslpersistantdata'
    if nested and not any(field in text.casefold() for field in _INPUT_STRUCTS):
        return
    for name, start, end in _struct_fields(text):
        value = text[start:end].strip()
        if nested:
            if name in _INPUT_STRUCTS:
                for a, b, default in _key_overrides(name, value):
                    yield start + a, start + b, default
        elif name in ('actionkeylist', 'axiskeylist') and value not in ('', '()'):
            yield start, end, '()'
        elif name == 'bhaskeysettingschanged' and value.casefold() not in ('false', '0'):
            yield start, end, 'False'


def _reset_input(lines, start, end):
    for i in range(start + 1, end):
        match = _read_setting(lines[i])
        if not match or match[2].casefold() not in _INPUT_NAMES:
            continue
        value = match[3]
        for a, b, default in reversed(list(_key_overrides(match[2], value))):
            value = value[:a] + default + value[b:]
        lines[i] = match[1] + value + match[4] + (match[5] or '')


def _patch_section(lines, start, end, values, newline, *, add_missing=True):
    keys = {key.casefold(): key for key in values}
    seen = set()
    for i in range(start + 1, end):
        match = _SETTING.fullmatch(lines[i])
        if not match or not (key := keys.get(match[2].casefold())):
            continue
        seen.add(key)
        expected = values[key]
        if match[3].casefold() == expected.casefold():
            continue
        if expected.endswith('.000000') and re.fullmatch(rf"{expected.removesuffix('.000000')}(?:\.0+)?", match[3]):
            continue
        lines[i] = match[1] + expected + match[4] + (match[5] or '')
    if add_missing:
        missing = [f'{k}={v}{newline}' for k, v in values.items() if k not in seen]
        if missing and not lines[end - 1].endswith('\n'):
            lines[end - 1] += newline
        lines[end:end] = missing


def fixed_config(original: bytes, size: tuple[int, int] = FIXED_SIZE, *, default_keys=True) -> bytes:
    """Build the temporary profile without querying the desktop or writing files."""
    text = original.decode('utf-8-sig')
    if '\x00' in text:
        raise ValueError('不支持此配置编码，未修改文件。')
    lines = text.splitlines(keepends=True)
    headers = [(i, m[1].casefold()) for i, line in enumerate(lines) if (m := _HEADER.match(line))]
    sections = [name for _, name in headers]
    if sections.count(_GAME_SECTION) != 1 or sections.count('scalabilitygroups') > 1:
        raise ValueError('PUBG 配置区段缺失或重复，未修改文件。')
    newline = '\r\n' if '\r\n' in text else '\n'
    display = _display_values(size)
    quality = {'sg.ResolutionQuality': FIXED_SCALE}
    # Work backwards so inserting keys never invalidates the remaining section offsets.
    end = len(lines)
    for start, name in reversed(headers):
        if name == _GAME_SECTION:
            settings = {**_FIXED, **display, 'ScreenScale': FIXED_SCALE}
            if default_keys:
                _reset_input(lines, start, end)
                settings['bHasKeySettingsChanged'] = 'False'
            _patch_section(lines, start, end, settings, newline)
        elif name == 'scalabilitygroups':
            _patch_section(lines, start, end, quality, newline)
        elif name == _ENGINE_SECTION:
            # Some profiles also store resolution keys in the base engine section.
            _patch_section(lines, start, end, display, newline, add_missing=False)
        end = start
    if 'scalabilitygroups' not in sections:
        if not lines[-1].endswith('\n'):
            lines[-1] += newline
        lines.extend([f'[ScalabilityGroups]{newline}', f'sg.ResolutionQuality={FIXED_SCALE}{newline}'])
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
    wanted = (*_FIXED, 'ScreenScale', 'sg.ResolutionQuality', *_display_values(FIXED_SIZE),
              'bHasKeySettingsChanged', *_INPUT_FIELDS, 'LobbyCustomFrameRateLimit')
    names = {key.casefold(): key for key in wanted}
    section = None
    game, fallback = {}, {}
    for line in text.splitlines():
        if header := _HEADER.match(line):
            section = header[1].casefold()
        elif (match := _read_setting(line)) and (key := names.get(match[2].casefold())):
            if section == _GAME_SECTION:
                game[key] = match[3]
            elif section == _ENGINE_SECTION or (section == 'scalabilitygroups' and key == 'sg.ResolutionQuality'):
                fallback[key] = match[3]
    return {**fallback, **game}


def _frame_limit(values, prefix):
    mode = values.get(prefix + 'FrameRateLimitType', '').casefold()
    if mode in ('unlimited', 'unlimit'):
        return '不限帧'
    if mode in ('displaybased', 'display_based'):
        return '跟随显示器'
    if mode.startswith('fixed_'):
        limit = mode[6:]
    elif mode in ('', 'customizable', 'custom'):
        limit = values.get(prefix + 'CustomFrameRateLimit')
        if not limit and not mode and prefix == 'InGame':
            limit = values.get('FrameRateLimit')
    else:
        return '未知'
    if not limit or not re.fullmatch(r'\d+(?:\.\d+)?', limit):
        return '—'
    fps = float(limit)
    return f'{fps:g} FPS' if fps else '不限帧'


def _key_status(values):
    flag = values.get('bHasKeySettingsChanged', '').casefold()
    if flag in ('true', '1'):
        return '自定义'
    recorded = flag in ('false', '0')
    for key in _INPUT_FIELDS:
        if not (value := values.get(key)):
            continue
        if key == 'TslPersistantData' and not any(name in value.casefold() for name in _INPUT_STRUCTS):
            continue
        try:
            if list(_key_overrides(key, value)):
                return '自定义'
            recorded = True
        except ValueError:
            return '未知'
    return '默认' if recorded else '未记录'


def describe_settings(values):
    width, height = values.get('ResolutionSizeX', '—'), values.get('ResolutionSizeY', '—')
    mode = {'0': '全屏', '1': '无边框', '2': '窗口化'}.get(values.get('FullscreenMode'), '未知模式')
    scale = values.get('ScreenScale') or values.get('sg.ResolutionQuality') or '—'
    scale = scale.removesuffix('.000000')
    culture = values.get('CultureName', '').strip('"')
    language = {'zh-cn': '简体中文', 'zh-hans': '简体中文', 'zh-tw': '繁体中文', 'zh-hant': '繁体中文',
                'en': '英语', 'en-us': '英语'}.get(culture.lower().replace('_', '-'), culture or '—')
    color = values.get('ColorBlindType', '')
    color = {'0': '关闭', '1': '开启（类型 1）', '2': '开启（类型 2）', '3': '开启（类型 3）'}.get(color, color or '—')
    return (f'当前文件（只读）：{width}×{height} · {mode} · 渲染比例 {scale}%\n'
            f'帧率上限：大厅 {_frame_limit(values, "Lobby")} · 对局 {_frame_limit(values, "InGame")}\n'
            f'语言：{language} · 键位：{_key_status(values)} · 色盲模式：{color}')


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
        for key, value in _display_values(FIXED_SIZE if preset == '1080p_borderless' else None).items():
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


class GameExitRequiredError(RuntimeError):
    """运行中的游戏无法加载任务所需的固定配置。"""


class ProfileRecoveryError(RuntimeError):
    """旧备份尚未安全恢复；保持两份文件不变，交给用户处理。"""


class GameExitCancelled(ProfileRecoveryError):
    """用户选择保留游戏，推迟恢复配置。"""


@contextmanager
def _profile_guard(path):
    # 在 Steam 尚未创建游戏进程时，也不能把另一个控制台的活动备份当成遗留备份。
    # 只利用 Windows 命名对象的独占创建和句柄生命周期，进程异常退出后自动释放。
    import win32api
    import win32event
    import winerror
    key = sha256(os.fsencode(os.path.normcase(path.resolve()))).hexdigest()
    handle = win32event.CreateMutex(None, False, 'Local\\PubgBpSettings-' + key)
    try:
        if win32api.GetLastError() == winerror.ERROR_ALREADY_EXISTS:
            raise ProfileRecoveryError('另一个任务正在使用这份 PUBG 配置，请先停止该任务。')
        yield
    finally:
        handle.Close()


class AutoGameSession:
    """F10 / F8 任务会话。仅关闭经窗口和进程双重核实的游戏。"""
    def __init__(self, path=None):
        self.path = locate_settings(path)
        self.process = None
        self.backup = None
        self.owns_backup = False
        self.already_running = False
        self.launched = False
        self.confirm_exit: Callable[[], bool] | None = None
        self._lease = ExitStack()

    def _checked_path(self):
        path = self.path
        if path is None or path.name.casefold() != 'gameusersettings.ini' or path.is_symlink():
            raise FileNotFoundError('请选择有效的 PUBG GameUserSettings.ini，未启动任务。')
        return path

    def recover_pending(self):
        """启动或关闭时只做安全恢复，不启动游戏，也不向任何进程发送关闭消息。"""
        if self.path is None:
            return False
        path = self._checked_path()
        backup = path.with_suffix('.ini.afk-backup')
        if not backup.exists() and not backup.is_symlink():
            return False
        with _profile_guard(path):
            return self._recover_locked(path, backup)

    def _recover_locked(self, path, backup):
        if not backup.exists() and not backup.is_symlink():
            return False
        try:
            if backup.is_symlink() or not backup.is_file():
                raise ValueError('任务备份无效。')
            original = backup.read_bytes()
            current = path.read_bytes()
            if self.backup is not None and original != self.original:
                raise ValueError('本次任务备份内容已变化。')
            if not read_values(backup):
                raise ValueError('任务备份内容无效。')
            # 对照上次任务可能使用的两种窗口模式，不依赖现在连接的显示器。
            # 旧版任务保留了原键位。只接受两代模板的逐字节匹配，不能忽略键位差异。
            matches = any(current == fixed_config(original, size, default_keys=reset)
                          for reset in (False, True) for size in (FIXED_SIZE, (2560, 1440)))
            if current != original and not matches:
                raise ValueError('当前配置与临时配置不一致，可能有手动修改。')
            if game_running():
                raise ProfileRecoveryError('PUBG 仍在运行，已保留备份。请完全退出游戏后再启动任务。')
            if (path.is_symlink() or backup.is_symlink() or backup.read_bytes() != original
                    or path.read_bytes() != current):
                raise ValueError('校验期间配置或备份发生变化。')
            os.replace(backup, path)
            return True
        except (OSError, ValueError) as exc:
            raise ProfileRecoveryError(
                f'{exc} 未自动覆盖。请在「PUBG 配置」中选择「归档旧备份」保留当前设置，'
                f'或「恢复任务备份」使用原设置。若有手动备份，也可选择「恢复手动备份」。备份：{backup}') from exc

    def begin(self):
        path = self._checked_path()
        with ExitStack() as lease:
            lease.enter_context(_profile_guard(path))
            backup = path.with_suffix('.ini.afk-backup')
            if self._recover_locked(path, backup):
                print('启动任务前：已自动恢复上次任务的 PUBG 设置。')
            self._begin_locked(path, backup)
            if self.owns_backup:
                self._lease = lease.pop_all()

    def _begin_locked(self, path, backup):
        original = path.read_bytes()
        self.already_running = game_running()
        size = display_size(running=self.already_running)
        prepared = fixed_config(original, size)
        mode = '无边框' if size == FIXED_SIZE else '窗口化'
        print(f'显示器 {size[0]}×{size[1]}，任务画面：1920×1080 · {mode} · 渲染比例 100%。')
        if not read_values(path) or path.read_bytes() != original:
            raise RuntimeError('配置不可识别或正在变化，未启动任务。')
        if self.already_running and prepared != original:
            raise GameExitRequiredError('请先完全退出 PUBG 再启动任务，运行中的游戏无法加载固定配置。')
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
        path = self._checked_path()
        with _profile_guard(path):
            backup = path.with_suffix('.ini.afk-backup')
            if not backup.is_file() or backup.is_symlink() or not read_values(backup):
                raise ValueError('未找到可用的任务备份。')
            fixed_config(backup.read_bytes(), default_keys=False)  # Validate the original section without changing its bytes.
            if game_running():
                raise RuntimeError('请先完全退出 PUBG，再恢复任务备份。')
            os.replace(backup, self.path)

    def archive_pending(self):
        """Explicitly keep current settings and retain the old backup under a unique name."""
        path = self._checked_path()
        with _profile_guard(path):
            backup = path.with_suffix('.ini.afk-backup')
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

    def _close_target_running(self):
        import win32gui
        import win32process
        proc = self.process
        if not proc.is_running():
            return False
        if (not win32gui.IsWindow(self.hwnd) or win32process.GetWindowThreadProcessId(self.hwnd)[1] != proc.pid
                or proc.name().casefold() != 'tslgame.exe' or not proc.is_running()):
            raise RuntimeError('无法确认原游戏窗口，未关闭其他窗口。')
        return True

    def _close_game(self):
        import psutil
        import win32con
        import win32gui
        if not self._close_target_running():
            return monotonic() + 30
        if self.confirm_exit is None or self.confirm_exit() is not True:
            raise GameExitCancelled('未确认退出 PUBG，已保留配置备份。请完全退出游戏后再恢复配置。')
        # 等待用户确认不占用进程退出时间；弹窗期间窗口可能已关闭或被复用。
        deadline = monotonic() + 30
        if not self._close_target_running():
            return deadline
        win32gui.PostMessage(self.hwnd, win32con.WM_CLOSE, 0, 0)
        print('任务结束：已请求正常关闭 PUBG，等待进程退出（最多 30 秒）。')
        try:
            self.process.wait(timeout=30)
        except psutil.TimeoutExpired as exc:
            raise RuntimeError('PUBG 尚未退出，请确认游戏退出提示。') from exc
        return deadline

    def finish(self):
        if not self.owns_backup:
            return
        try:
            deadline = None
            if self.launched and self.process is not None:
                deadline = self._close_game()
            # 窗口进程退出后，其他同名进程可能仍在收尾。共用 30 秒，不关闭其他进程。
            while game_running():
                remaining = deadline - monotonic() if deadline is not None else 0
                if remaining <= 0:
                    raise RuntimeError('仍有 PUBG 进程，禁止覆盖运行中的设置。')
                sleep(min(.25, remaining))
            if self.path.is_symlink():
                raise RuntimeError('配置路径已变更，拒绝还原。')
            if self.backup.is_symlink() or self.backup.read_bytes() != self.original:
                raise RuntimeError('任务备份内容已变化，拒绝还原。')
            if (not self.launched or self.process is None) and self.path.exists() and self.path.read_bytes() not in (self.prepared, self.original):
                raise RuntimeError('未接管游戏，配置被其他程序修改。')
            os.replace(self.backup, self.path)
            print('任务结束：已恢复启动前的 PUBG 设置。')
        except GameExitCancelled:
            raise
        except Exception as exc:
            raise ProfileRecoveryError(f'{exc} 未恢复配置，备份保留在：{self.backup}。退出控制台或下次启动时将再次安全检查。') from exc
        finally:
            self.owns_backup = False
            self._lease.close()

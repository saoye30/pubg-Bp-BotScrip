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
        return any(p.info.get('name', '').casefold() == 'tslgame.exe'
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

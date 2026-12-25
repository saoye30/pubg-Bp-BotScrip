"""Independent, reusable snapshots of the selected PUBG profile."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
from stat import S_ISREG

from core import pubg_settings as settings


@dataclass(frozen=True)
class _Snapshot:
    device: int
    inode: int
    modified: int
    data: bytes


def _snapshot(path: Path, *, links=1) -> _Snapshot | None:
    # Unlike exists(), lstat distinguishes a missing file from a dangling link.
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not S_ISREG(info.st_mode) or info.st_nlink != links:
        raise ValueError(f'配置或备份不是独立的普通文件：{path.name}')
    return _Snapshot(info.st_dev, info.st_ino, info.st_mtime_ns, path.read_bytes())


def _validated_bytes(path: Path, snapshot: _Snapshot | None) -> bytes:
    if snapshot is None:
        raise FileNotFoundError(f'未找到 {path.name}。')
    settings.fixed_config(snapshot.data, default_keys=False)  # Only validate, never publish patched bytes.
    if not settings.read_values(path):
        raise ValueError(f'无法识别 PUBG 配置：{path.name}')
    return snapshot.data


def _require_stopped():
    if settings.game_running():
        raise RuntimeError('请先完全退出 PUBG，再备份或还原配置。')


def _check_files(expected):
    for path, before in expected.items():
        if _snapshot(path) != before:
            raise RuntimeError(f'操作期间文件发生变化，已停止：{path.name}')


@contextmanager
def _stage(path, data):
    staged = settings._stage_bytes(path, data)
    try:
        _require_stopped()
        saved = _snapshot(staged)
        if saved is None or saved.data != data:
            raise RuntimeError('临时文件校验失败，未覆盖原文件。')
        yield staged, saved
    finally:
        staged.unlink(missing_ok=True)


def _move_exclusive(source, target, original):
    # Like archive_pending, but already inside the task lease. Never clobber a collision.
    os.link(source, target)
    try:
        if _snapshot(target, links=2) != original or _snapshot(source, links=2) != original:
            raise RuntimeError('归档期间任务备份发生变化。')
        source.unlink()
    except BaseException:
        if os.path.samestat(source.lstat(), target.lstat()):
            target.unlink()
        raise


@contextmanager
def _archive_pending(path: Path, pending: _Snapshot | None):
    if pending is None:
        yield None
        return
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    archive = path.with_name(f'{path.stem}.{stamp}.afk-backup')
    _move_exclusive(path, archive, pending)
    try:
        yield archive
    except BaseException:
        try:
            _move_exclusive(archive, path, pending)
        except Exception as exc:
            raise settings.ProfileRecoveryError(
                f'还原失败，无法移回任务备份，请检查归档：{archive}') from exc
        raise


class ManualBackup:
    def __init__(self, path: str | Path | None = None):
        self._path = settings.AutoGameSession(path)._checked_path().absolute()
        self._pending = self.path.with_suffix('.ini.afk-backup')
        self._preview = None

    @property
    def path(self) -> Path:
        return self._path

    @property
    def backup(self) -> Path:
        return self.path.with_suffix('.ini.manual-backup')

    def _sources(self):
        files = _snapshot(self.path), _snapshot(self.backup), _snapshot(self._pending)
        if self._preview is not None and self._preview != files:
            raise RuntimeError('确认期间配置或备份已变化，请重新读取后再操作。')
        return files

    def preview(self) -> datetime | None:
        """Bind confirmation to the displayed backup and the files it would replace."""
        self._preview = self._sources()
        manual = self._preview[1]
        return datetime.fromtimestamp(manual.modified / 1_000_000_000) if manual else None

    def create(self, *, replace=False) -> Path:
        """Publish a new backup, replacing an existing one only on explicit consent."""
        with settings._profile_guard(self.path):
            _require_stopped()
            current, old, pending = self._sources()
            if pending is not None:
                raise RuntimeError('存在未处理的任务备份，请先恢复或归档，再手动备份。')
            if old is not None and replace is not True:
                raise FileExistsError('手动备份已存在，未确认覆盖。')
            data = _validated_bytes(self.path, current)
            with _stage(self.path, data) as (staged, _):
                _check_files({self.path: current, self._pending: None, self.backup: old})
                if old is None:
                    os.link(staged, self.backup)
                else:
                    os.replace(staged, self.backup)
            self._preview = None
            return self.backup

    def restore(self) -> Path | None:
        """Restore exact bytes. Return the archived task backup path, if any."""
        with settings._profile_guard(self.path):
            _require_stopped()
            current, manual, pending = self._sources()
            _validated_bytes(self.path, current)
            data = _validated_bytes(self.backup, manual)
            with _stage(self.path, data) as (staged, saved):
                expected = {self.backup: manual, self._pending: pending, self.path: current}
                _check_files(expected)
                with _archive_pending(self._pending, pending) as archive:
                    if archive is not None:
                        _require_stopped()
                        expected[self._pending] = None
                        _check_files({archive: pending, staged: saved, **expected})
                    os.replace(staged, self.path)
                    self._preview = None
                    return archive

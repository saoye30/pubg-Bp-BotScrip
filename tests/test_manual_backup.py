"""Manual profile operations use only synthetic data and a mocked game process."""
import os
from pathlib import Path
from stat import S_IFLNK, S_ISLNK
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from core import pubg_settings as settings
from core.manual_backup import ManualBackup


ORIGINAL = (b'\xef\xbb\xbf[/Script/TslGame.TslGameUserSettings]\r\nScreenScale=83\r\n'
            b'CustomInputSettings=unknown-format\r\n[Other]\r\nKeep=unchanged')
CURRENT = ORIGINAL.replace(b'83', b'91')
TASK = ORIGINAL.replace(b'83', b'77')
PENDING = 'GameUserSettings.ini.afk-backup'


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'game_running', lambda: False)
    path = tmp_path / 'GameUserSettings.ini'
    path.write_bytes(CURRENT)
    manual = ManualBackup(str(path))
    manual.backup.write_bytes(ORIGINAL)
    yield manual
    assert not list(tmp_path.glob('.pubg-afk-*'))


def test_discovery_binds_one_profile_and_restores_exact_bytes_repeatedly(profile, tmp_path):
    first, second, _ = settings.candidate_paths(tmp_path)
    second.parent.mkdir(parents=True)
    second.write_bytes(ORIGINAL)
    manual = ManualBackup(None)
    assert manual.path == second
    assert manual.backup == second.parent / 'GameUserSettings.ini.manual-backup'
    first.parent.mkdir(parents=True)
    first.write_bytes(TASK)
    assert manual.create() == manual.backup
    for _ in range(2):
        second.write_bytes(CURRENT)
        assert manual.restore() is None
        assert second.read_bytes() == manual.backup.read_bytes() == ORIGINAL
    assert first.read_bytes() == TASK
    assert not first.with_suffix('.ini.manual-backup').exists()


def test_never_falls_back_to_another_profile_or_legacy_backup(profile, tmp_path):
    first = settings.candidate_paths(tmp_path)[0]
    first.parent.mkdir(parents=True)
    first.write_bytes(TASK)
    other = tmp_path / 'Other.ini'
    other.write_bytes(ORIGINAL)
    for wrong in (other, tmp_path / 'missing' / profile.path.name):
        with pytest.raises(FileNotFoundError):
            ManualBackup(wrong)
    profile.backup.unlink()
    profile.path.with_suffix('.ini.codex-backup').write_bytes(TASK)
    with pytest.raises(FileNotFoundError):
        profile.restore()
    assert profile.path.read_bytes() == CURRENT


def test_only_explicit_overwrite_and_never_save_a_pending_task(profile, tmp_path):
    with pytest.raises(FileExistsError):
        profile.create()
    with pytest.raises(FileExistsError):
        profile.create(replace='yes')
    (tmp_path / PENDING).write_bytes(TASK)
    with pytest.raises(RuntimeError, match='任务备份'):
        profile.create(replace=True)
    assert profile.backup.read_bytes() == ORIGINAL
    assert (tmp_path / PENDING).read_bytes() == TASK
    (tmp_path / PENDING).unlink()
    assert profile.create(replace=True) == profile.backup
    assert profile.backup.read_bytes() == profile.path.read_bytes() == CURRENT


def test_restore_archives_task_exclusively_and_leaves_manual_reusable(profile, tmp_path):
    pending = tmp_path / PENDING
    pending.write_bytes(TASK)
    archive = profile.restore()
    assert archive.parent == tmp_path and archive.name.endswith('.afk-backup')
    assert archive.read_bytes() == TASK
    assert not pending.exists()
    assert profile.path.read_bytes() == profile.backup.read_bytes() == ORIGINAL
    profile.path.write_bytes(CURRENT)
    assert profile.restore() is None
    assert profile.path.read_bytes() == ORIGINAL
    assert archive.read_bytes() == TASK


@pytest.mark.parametrize('bad', [b'[Other]\nScreenScale=80', b'[/Script/TslGame.TslGameUserSettings]\nUnknown=1',
                                 ORIGINAL + b'\x00', ORIGINAL + b'\xff'])
def test_reject_unrecognized_config_or_manual_backup_before_archiving(profile, tmp_path, bad):
    profile.path.write_bytes(bad)
    with pytest.raises(ValueError):
        profile.create(replace=True)
    assert profile.backup.read_bytes() == ORIGINAL
    (tmp_path / PENDING).write_bytes(TASK)
    for current, manual in [(bad, ORIGINAL), (CURRENT, bad)]:
        profile.path.write_bytes(current)
        profile.backup.write_bytes(manual)
        with pytest.raises(ValueError):
            profile.restore()
        assert profile.path.read_bytes() == current
        assert profile.backup.read_bytes() == manual
        assert (tmp_path / PENDING).read_bytes() == TASK


@pytest.mark.parametrize('operation', ['create', 'restore'])
def test_respects_active_task_and_process_checks_before_and_after_staging(profile, operation):
    action = profile.restore if operation == 'restore' else lambda: profile.create(replace=True)
    with settings._profile_guard(profile.path), pytest.raises(settings.ProfileRecoveryError):
        action()
    for states in ([True], [False, True], [False, RuntimeError('unknown')]):
        with patch.object(settings, 'game_running', side_effect=states), pytest.raises(RuntimeError):
            action()
        assert profile.path.read_bytes() == CURRENT
        assert profile.backup.read_bytes() == ORIGINAL


@pytest.mark.parametrize('operation', ['create', 'restore'])
@pytest.mark.parametrize('target', ['path', 'backup', 'pending', 'staged'])
def test_concurrent_change_blocks_publication(profile, tmp_path, operation, target):
    stage = settings._stage_bytes
    pending = tmp_path / PENDING
    if operation == 'restore':
        pending.write_bytes(TASK)

    def edit(path, data):
        staged = stage(path, data)
        files = dict(path=profile.path, backup=profile.backup, pending=pending, staged=staged)
        files[target].write_bytes(b'concurrent')
        return staged

    with patch.object(settings, '_stage_bytes', edit), pytest.raises(RuntimeError):
        if operation == 'restore':
            profile.restore()
        else:
            profile.create(replace=True)
    assert profile.path.read_bytes() == (b'concurrent' if target == 'path' else CURRENT)
    assert profile.backup.read_bytes() == (b'concurrent' if target == 'backup' else ORIGINAL)
    if target == 'pending' or operation == 'restore':
        assert pending.read_bytes() == (b'concurrent' if target == 'pending' else TASK)


def test_first_publication_is_exclusive_even_when_replace_requested(profile):
    profile.backup.unlink()
    link = os.link

    def collision(source, target):
        target.write_bytes(TASK)
        link(source, target)

    with patch.object(os, 'link', collision), pytest.raises(FileExistsError):
        profile.create(replace=True)
    assert profile.backup.read_bytes() == TASK
    assert profile.path.read_bytes() == CURRENT


@pytest.mark.parametrize('failure', ['link', 'unlink', 'replace', 'game'])
def test_archive_or_restore_failure_preserves_all_originals(profile, tmp_path, failure):
    pending = tmp_path / PENDING
    pending.write_bytes(TASK)
    unlink = Path.unlink

    def deny_pending(path, **kwargs):
        if path == pending:
            raise PermissionError('locked')
        unlink(path, **kwargs)

    if failure == 'game':
        fault = patch.object(settings, 'game_running', side_effect=[False, False, True])
    elif failure == 'unlink':
        fault = patch.object(Path, 'unlink', deny_pending)
    else:
        fault = patch.object(os, failure, side_effect=PermissionError('locked'))
    with fault, pytest.raises((PermissionError, RuntimeError)):
        profile.restore()
    assert profile.path.read_bytes() == CURRENT
    assert profile.backup.read_bytes() == ORIGINAL
    assert pending.read_bytes() == TASK
    assert list(tmp_path.glob('*.afk-backup')) == [pending]


def test_rollback_never_replaces_a_new_task_backup(profile, tmp_path):
    pending = tmp_path / PENDING
    pending.write_bytes(TASK)

    def fail(source, target):
        pending.write_bytes(b'new task')
        raise PermissionError('locked')

    with patch.object(os, 'replace', fail), pytest.raises(settings.ProfileRecoveryError, match='归档'):
        profile.restore()
    assert profile.path.read_bytes() == CURRENT
    assert profile.backup.read_bytes() == ORIGINAL
    assert pending.read_bytes() == b'new task'
    archive, = tmp_path.glob('GameUserSettings.ini.*.afk-backup')
    assert archive.read_bytes() == TASK


@pytest.mark.parametrize('target', ['path', 'backup', 'pending'])
def test_refuse_links_including_dangling_links(profile, tmp_path, target, monkeypatch):
    path = {'path': profile.path, 'backup': profile.backup, 'pending': tmp_path / PENDING}[target]
    other = tmp_path / 'other.ini'
    path.unlink(missing_ok=True)
    try:
        path.symlink_to(other)
    except OSError as exc:
        if getattr(exc, 'winerror', None) != 1314:
            raise
        # Windows without developer mode: emulate the link's lstat, not the safety check.
        lstat = Path.lstat
        monkeypatch.setattr(Path, 'lstat', lambda p: SimpleNamespace(st_mode=S_IFLNK) if p == path else lstat(p))
    for exists in (False, True):
        if exists:
            other.write_bytes(TASK)
        with pytest.raises(ValueError):
            profile.create(replace=True)
        with pytest.raises(ValueError):
            profile.restore()
        assert S_ISLNK(path.lstat().st_mode)
        assert other.exists() == exists
        if exists:
            assert other.read_bytes() == TASK


def test_failed_replace_keeps_previous_manual_backup(profile):
    with patch.object(os, 'replace', side_effect=PermissionError('locked')), pytest.raises(PermissionError):
        profile.create(replace=True)
    assert profile.path.read_bytes() == CURRENT
    assert profile.backup.read_bytes() == ORIGINAL


def test_do_not_alias_another_profiles_backup(profile, tmp_path):
    other = tmp_path / 'other.ini'
    os.link(profile.backup, other)
    with pytest.raises(ValueError):
        profile.create(replace=True)
    with pytest.raises(ValueError):
        profile.restore()
    assert profile.path.read_bytes() == CURRENT
    assert profile.backup.read_bytes() == other.read_bytes() == ORIGINAL


@pytest.mark.parametrize('operation', ['create', 'restore'])
def test_confirmation_cannot_apply_to_a_different_manual_backup(profile, operation):
    assert profile.preview() is not None
    profile.backup.write_bytes(TASK)
    with pytest.raises(RuntimeError, match='确认期间'):
        if operation == 'create':
            profile.create(replace=True)
        else:
            profile.restore()
    assert profile.path.read_bytes() == CURRENT
    assert profile.backup.read_bytes() == TASK

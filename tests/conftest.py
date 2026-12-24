"""Keep automatic PUBG config discovery away from the local player profile."""
import pytest


@pytest.fixture(autouse=True)
def isolate_pubg_profile(monkeypatch, tmp_path):
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))

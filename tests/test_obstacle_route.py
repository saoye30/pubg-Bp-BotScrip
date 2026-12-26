"""仅用合成帧复现近身横沿在后退中迅速离开视野的情况。"""
import cv2
import numpy as np
import pytest

from core.ground import LocalRoute


def scene():
    return np.full((135, 240, 3), 80, np.uint8)


def ledge(offset=0):
    frame = scene()
    # 左端未完全覆盖左肩，顶沿略斜，下沿接近水平。
    for x in range(85, 182):
        y = 74 - (x - 85) // 18 + offset
        frame[y:83 + offset, x] = 145
    return frame


def rails():
    frame = scene()
    frame[69:74, 60:180] = frame[91:96, 60:180] = 20
    frame[69:110, 97:100] = 20
    return frame


@pytest.mark.parametrize('bar', [ledge, rails])
def test_confirm_near_bar_during_short_retreat_then_only_detour(bar):
    route = LocalRoute()
    near = cv2.resize(bar(), (1280, 720))
    assert route.update(near, 0, True, stuck=True) == 'back'
    assert route.update(near, .04, True) == 'back'
    assert route.update(np.roll(near, -10, axis=0), .12, True) == 'vault'
    assert route.until == 0 and not route.backing
    assert route.update(near, .25, True) is None
    assert route.update(near, 2, True, stuck=True) == 'back'
    assert route.update(near, 2.12, True) == 'back'
    assert route.update(near, route.until, True) in ('a', 'd')


def test_fresh_sloped_ledge_at_end_of_normal_retreat():
    route = LocalRoute()
    assert route.update(scene(), 0, True, stuck=True) == 'back'
    assert route.update(ledge(), .15, True) == 'back'
    assert route.update(ledge(), route.until, True) == 'vault'


def test_old_or_unrelated_evidence_cannot_trigger_early_vault():
    for changed in (scene(), ledge(13), 255 - ledge(), 255 - rails()):
        route = LocalRoute()
        assert route.update(ledge(), 0, True, stuck=True) == 'back'
        assert route.update(changed, .12, True) == 'back'
        assert route.update(ledge(), .24, True) == 'back'
        assert route.update(scene(), route.until, True) in ('a', 'd')


def test_late_sample_does_not_reuse_near_bar():
    route = LocalRoute()
    assert route.update(ledge(), 1, True, stuck=True) == 'back'
    assert route.update(ledge(), 1.4, True) == 'back'
    assert route.update(scene(), route.until, True) in ('a', 'd')


def test_veto_or_stop_cancels_near_bar_confirmation():
    for veto in (0, 1, 2):
        route = LocalRoute()
        for i, now in enumerate((0, .05, .15)):
            assert route.update(ledge(), now, True, stuck=True, allow_vault=i != veto) == 'back'
        assert route.update(ledge(), route.until, True) in ('a', 'd')
    route = LocalRoute()
    assert route.update(ledge(), 0, True, stuck=True) == 'back'
    assert route.update(ledge(), .12, False) is None
    assert route.update(ledge(), .15, True) is None
    assert not route.until


def test_pillar_window_grid_seam_and_broken_text_are_not_bars():
    pillar, grid, seam, text = scene(), rails(), scene(), scene()
    pillar[45:, 108:156] = 165
    grid[47:112:5, 70:170] = 190
    seam[72:74, 70:170] = 170
    text[79:86, 70:170:3] = 255
    grille = rails()
    for x in range(72, 168, 8):
        grille[69:96, x:x+2] = 20
    for frame in (pillar, grid, seam, text, grille):
        route = LocalRoute()
        assert route.update(frame, 0, True, stuck=True) == 'back'
        assert route.update(frame, .12, True) == 'back'
        assert route.update(frame, route.until, True) in ('a', 'd')

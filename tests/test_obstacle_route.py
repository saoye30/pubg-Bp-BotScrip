"""用合成帧验证落地选路和受阻后的短退、翻越。"""
import cv2
import numpy as np
import pytest

from core.ground import LocalRoute, open_landing_lane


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


def field():
    # 缓慢变化的地面亮度，带少量细碎纹理。
    gray = np.arange(135)[:, None] + np.random.default_rng(7).integers(40, 60, (135, 240))
    return cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize('side', ['a', 'd'])
def test_landing_rechecks_preferred_lane_every_frame(side):
    frame = field()
    view = frame if side == 'a' else frame[:, ::-1]
    other = 'd' if side == 'a' else 'a'
    assert open_landing_lane(frame) == 'w'
    assert open_landing_lane(frame, side) == side
    view[54:110, 112:128] = 30  # 正前方立柱
    view[65:102, 155:186:4] = 235  # 另一侧密集竖格
    assert open_landing_lane(frame, 'w') == side
    assert open_landing_lane(frame, other) == side
    view[79:83, 44:94] = 95  # 原先畅通的一侧也出现横栏
    assert open_landing_lane(frame, side) is None


def test_landing_ignores_hud_and_minimap():
    frame = field()
    frame[:32:2] = frame[112::2] = 255
    large = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_NEAREST)
    # 小地图从 x=1424 开始，左边框再向外占一个缩小像素。
    large[680:, 1416:1424] = 0
    large[680:, 1424:] = 255
    assert open_landing_lane(large) == 'w'
    assert open_landing_lane(large, 'd') == 'd'
    large[720:752, 1152:1408] = 30  # 小地图左边的近处横栏仍须生效。
    assert open_landing_lane(large, 'd') == 'w'


def test_landing_refuses_blank_wall_rails_and_clutter_even_when_moving():
    wall, fence, clutter = field(), field(), field()
    wall[74:94] = 115
    fence[69:74] = fence[91:96] = 65
    clutter[55:110:3, ::3] = 245
    for frame in (scene() * 0, np.full_like(scene(), 255), wall, fence, clutter):
        assert open_landing_lane(frame, 'w') is None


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

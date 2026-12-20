"""真人化输入：时长、节奏、轨迹都带可复现随机性（不依赖 Windows 或游戏窗口）。

所有函数只做数值/回调计算，便于离线单测；真正发事件的函数在 mixins/bot 里。
"""
import math
import random
import time


def lognormal_delay(median, sigma=0.25, low=0.0, high=None):
    """以 median 为中位数、sigma 为对数标准差的正数时长（秒）。"""
    value = median * math.exp(random.gauss(0.0, sigma))
    if high is not None:
        value = min(high, value)
    return max(low, value)


def hold_time(lo=0.035, med=0.08, hi=0.18, sigma=0.35):
    """单次按键的按住时长。"""
    return min(hi, max(lo, lognormal_delay(med, sigma)))


def click_hold(lo=0.045, med=0.075, hi=0.14, sigma=0.35):
    """鼠标按下到松开的时长。"""
    return min(hi, max(lo, lognormal_delay(med, sigma)))


def react_time(lo=0.14, med=0.22, hi=0.36):
    """看到提示后的反应延迟。"""
    return min(hi, max(lo, lognormal_delay(med, 0.25)))


def jitter_point(x, y, sx=5.0, sy=4.0):
    """在高斯落点附近的屏幕坐标，模拟手抖。"""
    return int(round(x + random.gauss(0.0, sx))), int(round(y + random.gauss(0.0, sy)))


def _ease(u):
    return u * u * (3.0 - 2.0 * u)


def cursor_path(x0, y0, x1, y1, *, rng=random, hz=120):
    """(t, x, y) 序列：贝塞尔主段 → 2~4% 过冲 → 回正到终点。

    t 为相对起点的秒数，严格递增；最后一点坐标精确等于 (x1, y1)。
    """
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return []
    dur = min(0.9, max(0.06, (0.06 + 0.012 * math.sqrt(dist))
                       * math.exp(rng.gauss(0.0, 0.2))))
    ctrl = (x0 + dx * rng.uniform(0.3, 0.7) + dy * rng.uniform(-0.1, 0.1),
            y0 + dy * rng.uniform(0.3, 0.7) - dx * rng.uniform(-0.1, 0.1))
    over = rng.uniform(0.02, 0.045) if dist > 80 else 0.0
    ox = x1 + dx * over + rng.uniform(-1, 1)
    oy = y1 + dy * over + rng.uniform(-1, 1)
    main = max(8, int(dur * 0.8 * hz))
    settle = max(4, int(dur * 0.2 * hz))
    points = []
    for i in range(1, main + 1):
        u = _ease(i / main)
        points.append((dur * 0.8 * i / main,
                       (1 - u) ** 2 * x0 + 2 * (1 - u) * u * ctrl[0] + u * u * ox,
                       (1 - u) ** 2 * y0 + 2 * (1 - u) * u * ctrl[1] + u * u * oy))
    for j in range(1, settle + 1):
        u = _ease(j / settle)
        points.append((dur * (0.8 + 0.2 * j / settle),
                       ox + (x1 - ox) * u, oy + (y1 - oy) * u))
    path = []
    last_t = 0.0
    for t, px, py in points:
        t = max(last_t + 0.0005, t)
        last_t = t
        path.append((t, int(round(px)), int(round(py))))
    path[-1] = (path[-1][0], int(round(x1)), int(round(y1)))
    return path


def play_cursor_path(path, set_pos, *, cancelled=None):
    """按真实节奏播放光标轨迹；cancelled() 为真时提前返回 False。"""
    start = time.perf_counter()
    for t, px, py in path:
        wait = start + t - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        if cancelled is not None and cancelled():
            return False
        set_pos(px, py)
    return True

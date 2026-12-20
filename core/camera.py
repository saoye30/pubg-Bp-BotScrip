"""按绝对时间调度相对位移；轨迹生成不依赖 Windows 或游戏窗口。"""
import math
import random
import time


def camera_steps(dx, dy, *, step_ms, scale, sway, duration=None, phase=0.0,
                 human=False, rng=None):
    dx, dy = round(dx), round(dy)
    distance = math.hypot(dx, dy)
    if not distance:
        return
    if duration is None:
        duration = min(0.16, (0.012 + 0.004 * math.sqrt(distance)) * max(0.1, scale))
    if human:
        rng = rng or random
        # 每次转向时长浮动 ±15% 左右，相位带随机初相，避免固定节拍。
        duration *= math.exp(rng.gauss(0.0, 0.16))
        phase += rng.uniform(0.0, math.tau)
    count = max(1, min(math.ceil(distance), math.ceil(duration * 1000 / max(1, step_ms))))
    # 微调和垂直动作不加浮动。弧线起点、终点及其斜率都为零。
    arc = 0.0
    if not dy and abs(dx) > 40:
        arc = max(0, sway) * min(1.0, (abs(dx) - 40) / 160) * math.cos(phase)
    tremor = rng.gauss(0.0, 0.9) if human else 0.0
    last_x = last_y = 0
    last_offset = 0.0
    for i in range(1, count + 1):
        t = i / count
        # 真人快出慢回：前段冲得快、后段修正慢；空弧线两端仍为零。
        progress = (1.0 - (1.0 - t) ** 2.2) if human else t * t * (3 - 2 * t)
        bump = math.sin(math.pi * t) ** 2
        x = round(dx * progress)
        y = round(dy * progress + (arc + tremor) * bump)
        if (x, y) != (last_x, last_y):
            offset = duration * t
            if human:
                # 每步时间带微小抖动，但保持严格递增。
                offset = max(last_offset + 0.0005, offset + rng.gauss(0.0, 0.0015))
            last_offset = offset
            yield offset, x - last_x, y - last_y
            last_x, last_y = x, y


def play_motion(steps, send, cancelled):
    start = time.perf_counter()
    for offset, dx, dy in steps:
        remaining = start + offset - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        if cancelled():
            return False
        send(dx, dy)
    return True

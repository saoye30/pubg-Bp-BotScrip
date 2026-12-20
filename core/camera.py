"""按绝对时间调度相对位移；轨迹生成不依赖 Windows 或游戏窗口。"""
import math
import time


def camera_steps(dx, dy, *, step_ms, scale, sway, duration=None, phase=0.0):
    dx, dy = round(dx), round(dy)
    distance = math.hypot(dx, dy)
    if not distance:
        return
    if duration is None:
        duration = min(0.16, (0.012 + 0.004 * math.sqrt(distance)) * max(0.1, scale))
    count = max(1, min(math.ceil(distance), math.ceil(duration * 1000 / max(1, step_ms))))
    # 微调和垂直动作不加浮动。弧线起点、终点及其斜率都为零。
    arc = 0.0
    if not dy and abs(dx) > 40:
        arc = max(0, sway) * min(1.0, (abs(dx) - 40) / 160) * math.cos(phase)
    last_x = last_y = 0
    for i in range(1, count + 1):
        t = i / count
        progress = t * t * (3 - 2 * t)
        x = round(dx * progress)
        y = round(dy * progress + arc * math.sin(math.pi * t) ** 2)
        if (x, y) != (last_x, last_y):
            yield duration * t, x - last_x, y - last_y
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

"""类人镜头控制：反应延迟、抽样式微调、限速、死区、残余修正与偶发停顿。

纯控制器，不依赖 Windows 或游戏窗口，可离线单测。
把「每帧按偏差乘以增益暴力甩过去」换成：先反应一下 → 分几次甩过去 →
接近时放慢并留一点死区 → 停顿观察 → 偶尔再补一下小修正。
"""
import math
import random
import time


class HumanAim:
    """给定当前屏幕偏差 error（像素或计数），决定这一帧要发送的鼠标增量 dx。

    update() 每次调用都会返回整数增量；还没到反应时间/下一步时间时返回 0。
    """

    def __init__(self, *, rng=None, gain=0.55, deadzone=9.0, max_step=180.0,
                 latency=(0.14, 0.26), tick=(0.10, 0.20), noise=0.8,
                 settle=2, pause_chance=0.06):
        self.rng = rng or random
        self.gain = gain
        self.deadzone = deadzone
        self.max_step = max_step
        self.latency = latency
        self.tick = tick
        self.noise = noise
        self.settle = settle
        self.pause_chance = pause_chance
        self._rearm_at = None
        self._next_tick = 0.0
        self._residual = 0.0
        self._last_error = None
        self._settled = 0

    def reset(self):
        self._rearm_at = None
        self._next_tick = 0.0
        self._residual = 0.0
        self._last_error = None
        self._settled = 0

    def _rearm(self, now):
        lo, hi = self.latency
        self._rearm_at = now + self.rng.uniform(lo, hi)

    def update(self, error, now):
        if self._rearm_at is None:
            self._rearm(now)
        if now < self._rearm_at:
            return 0
        # 目标突然换边（偏差符号翻转且幅度明显）→ 重新反应一次，而不是瞬间甩头
        if (self._last_error is not None and abs(self._last_error) > self.deadzone * 1.5
                and error * self._last_error < 0):
            self._rearm(now)
            self._last_error = error
            return 0
        if now < self._next_tick:
            return 0

        # 本次修正结束后，排下一次修正的时间（带随机间隔，偶尔多想一下）
        tick = self.rng.uniform(*self.tick)
        if self.rng.random() < self.pause_chance:
            tick += self.rng.uniform(0.06, 0.16)
        self._next_tick = now + tick
        previous = self._last_error
        self._last_error = error

        if abs(error) <= self.deadzone:
            self._settled += 1
            return 0

        self._settled = 0
        # 大偏差时增益略高，小偏差时放慢精细调整
        scale = min(1.0, max(0.35, abs(error) / 80.0))
        delta = error * self.gain * scale
        delta += self.rng.gauss(0.0, self.noise + 0.012 * abs(delta))
        delta = max(-self.max_step, min(self.max_step, delta))
        # 过冲：这一拍的误差和上一拍方向相反时收敛速度减半并加一个短停顿
        if previous is not None and error * previous < 0:
            delta *= 0.5
            self._next_tick += self.rng.uniform(0.04, 0.12)
        self._residual += delta
        dx = int(round(self._residual))
        if dx == 0:
            return 0
        self._residual -= dx
        return dx


def ease_out(t):
    return 1.0 - (1.0 - t) ** 2.2


def human_sweep_step(direction, *, rng=None, base=70.0):
    """找不到目标时的搜索步长：方向 ±1，步长和停顿都带随机。"""
    rng = rng or random
    return int(direction * base * rng.uniform(0.7, 1.3))


def reaction_delay(*, rng=None, lo=0.14, med=0.22, hi=0.36):
    rng = rng or random
    value = med * math.exp(rng.gauss(0.0, 0.25))
    return min(hi, max(lo, value))


def now():
    return time.monotonic()

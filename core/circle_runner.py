# -*- coding: utf-8 -*-
"""安全区跑圈流程（按原版 _phase_circle_safe_zone_loop 的思路，接在现有地面流程里）。

每轮：
  1) 按 M 开大地图，等 `naozhong.png` 出现；
  2) 识别白圈（RANSAC）与玩家黄点（黄块质心）；
  3) 圈内 -> 关图等待；圈外且满足进圈方式/阶段/确认次数 -> 算进圈终点；
  4) 在地图上右键标出终点 -> 关图 -> 空格起身 -> 罗盘对准 -> Shift+W 跑一段 -> 停步 -> 按 Z 趴下。
地图 ROI / 白圈 / 黄点阈值均来自原版 build_default_config() 的 circle_* 默认值。
"""
from __future__ import annotations

import time

from core import humanize
from core.circle import (MAP_ROI, decide, find_player_centroid, find_safe_zone_circle, load_phase_templates,
                         phase_from_template)

CHECK_INTERVAL = 2.0
SETTLE_SECONDS = 0.4
MAP_OPEN_TIMEOUT = 4.0
BRAKE_SECONDS = 0.18
RUN_SECONDS = 20.0
PHASE_ROI = (1810, 740, 1905, 790)


class CircleRunner:
    def __init__(self, bot, *, interval=CHECK_INTERVAL, run_seconds=RUN_SECONDS):
        self.bot = bot
        self.interval = interval
        self.run_seconds = run_seconds
        self.next_check = 0.0
        self.outside = 0
        self.last_phase = None
        self.last_decision = None
        self.last_circle = None
        self.last_player = None
        self._phase_templates = None

    def _templates(self):
        if self._phase_templates is None:
            try:
                self._phase_templates = load_phase_templates(getattr(self.bot, 'image_dir', 'image'))
            except Exception:
                self._phase_templates = {}
        return self._phase_templates

    # ---- 基础封装（测试可单独替换） ----
    def _stopped(self):
        return bool(self.bot.check_interrupt())

    def _wait(self, seconds):
        return self.bot._wait_while_running(seconds)

    def _toggle_map(self):
        self.bot._human_key_hold('m', humanize.hold_time(0.07, 0.11, 0.2))

    def _map_open(self):
        """按 M 开图并等待 naozhong 模板出现；返回 (img, info) 或 (None, None)。"""
        self._toggle_map()
        deadline = time.monotonic() + MAP_OPEN_TIMEOUT
        while time.monotonic() < deadline:
            if not self._wait(0.4):
                return None, None
            img, info = self.bot.capture_game_screen()
            if img is not None and info is not None and self.bot.find_image(img, 'naozhong')[0]:
                return img, info
        return None, None

    def _close_map(self):
        self._toggle_map()
        self._wait(0.3)

    def _set_move(self, key, state):
        if getattr(self.bot, '_ground_keys', None) is not None:
            self.bot._set_ground_key(key, state)
        elif state:
            self.bot.human_key_tap(key)

    # ---- 主入口 ----
    def tick(self, now=None):
        """由地面主循环定期调用；返回 True 表示本轮执行了进圈动作。"""
        now = time.monotonic() if now is None else now
        if now < self.next_check:
            return False
        strategy = getattr(self.bot, 'strategy', None)
        if strategy is None or not getattr(strategy, 'circle_loop', True):
            return False
        self.next_check = now + self.interval
        if self._stopped():
            return False

        img, info = self._map_open()
        if img is None:
            print('跑圈：未能打开大地图，等待下一轮。')
            return False
        circle = find_safe_zone_circle(img, MAP_ROI)
        player = find_player_centroid(img, MAP_ROI)
        phase = phase_from_template(img, PHASE_ROI, self._templates())
        self.last_circle, self.last_player, self.last_phase = circle, player, phase
        if circle is None or player is None:
            self._close_map()
            print('跑圈：未识别到安全区或玩家，关闭地图等待下一轮。')
            return False

        self.outside = self.outside + 1 if not circle.contains(player) else 0
        decision = self.last_decision = decide(
            circle, player, entry_mode=strategy.circle_entry_mode,
            target_mode=strategy.circle_target_mode, phase=phase, outside_count=self.outside)
        if decision.action != 'run' or decision.target is None:
            self._close_map()
            if decision.action == 'die':
                print(f'跑圈：{decision.reason}，留在原地。')
            return False

        print(f'跑圈：{decision.reason}')
        self._mark_target(info, decision.target)
        self._close_map()
        self._stand_up()
        self._align(info)
        self._run()
        self.outside = 0
        return True

    def _mark_target(self, info, target):
        """地图还开着：把进圈终点右键标出来（坐标是 1920×1080 虚拟客户区）。"""
        x, y = self.bot.virtual_to_real_screen(target[0], target[1], info)
        if x is None or y is None:
            return
        self.bot._human_click(x, y, button='right')
        self._wait(0.4)

    def _stand_up(self):
        # 原版 circle_stand_up_before_run：先空格起身
        self.bot._ground_press('space')
        self._wait(0.3)

    def _align(self, info):
        """关图后用罗盘把标点方向对准正前方。"""
        self._wait(0.3)
        self.bot.compass_align(info)

    def _run(self):
        """Shift+W 朝标点跑一段（跑动途中不打断、不判断），然后停步按 Z 趴下。"""
        started = time.monotonic()
        self._set_move('shift', True)
        self._set_move('w', True)
        try:
            while time.monotonic() - started < self.run_seconds and not self._stopped():
                time.sleep(0.1)
        finally:
            self._set_move('w', False)
            self._set_move('shift', False)
        self._wait(BRAKE_SECONDS)
        self.bot._ground_press('c')
        self._wait(0.3)

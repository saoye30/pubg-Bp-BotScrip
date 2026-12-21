# -*- coding: utf-8 -*-
"""资源点连走 + 空包/强制补点（按原版 _phase_walk_resource_points 的思路复刻）。

每轮：
  1) 按 M 开大地图，等 naozhong 模板出现；
  2) 读当前已执行点位集合（本局内），按 `choose_next_point` 选离玩家最近的未执行点位；
     - 回退模式 off        ：不补点（不走路）
     - 回退模式 empty_only ：只有确认背包为空（主武器/附近物品都读不到）才继续去下一点
     - 回退模式 force_next ：不检查背包，到点后继续去最近的未执行点位
  3) 在地图上右键标出该点位 → 关图 → 罗盘对准 → Shift+W 跑一段 → 停步；
  4) 记该点已执行，下一轮继续选点，直到没有未执行点位。

坐标：点位是 MAP_SIZE（1080）地图像素坐标；点击时换算为虚拟客户区（加 map_offset）再换屏幕。
背包为空判定复用 core.inventory.read_inventory（需要先按 Tab 开背包，读不到返回 None 时保守不动）。
"""
from __future__ import annotations

import time

from core import humanize
from core.circle import MAP_ROI, find_player_centroid
from core.inventory import read_inventory
from core.strategy import RESOURCE_FALLBACK_OFF, choose_next_point

WALK_INTERVAL = 3.0
MAP_OPEN_TIMEOUT = 4.0
WALK_SECONDS = 15.0
BRAKE_SECONDS = 0.18


class ResourceWalker:
    def __init__(self, bot, *, interval=WALK_INTERVAL, run_seconds=WALK_SECONDS):
        self.bot = bot
        self.interval = interval
        self.run_seconds = run_seconds
        self.next_check = 0.0
        self.executed = set()
        self.last_target = None
        self.last_player = None

    # ---- 基础封装 ----
    def _stopped(self):
        return bool(self.bot.check_interrupt())

    def _wait(self, seconds):
        return self.bot._wait_while_running(seconds)

    def _toggle_map(self):
        self.bot._human_key_hold('m', humanize.hold_time(0.07, 0.11, 0.2))

    def _map_open(self):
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

    def reset(self):
        self.executed = set()
        self.last_target = None
        self.last_player = None
        self.next_check = 0.0

    def mark_executed(self, point_id):
        if point_id is not None:
            self.executed.add(point_id)

    # ---- 背包为空判定 ----
    def inventory_empty(self):
        """开背包读一次；返回 True/False；读不到返回 None（保守不动）。"""
        if not self.bot._ground_input_allowed():
            return None
        self.bot.human_key_tap('tab')
        try:
            if not self._wait(0.6):
                return None
            img, _ = self.bot.capture_game_screen()
            inv = read_inventory(img) if img is not None else None
            if inv is None:
                return None
            return inv.equipped is None and not inv.nearby
        except Exception:
            return None
        finally:
            self.bot.human_key_tap('tab')
            self._wait(0.3)

    # ---- 主入口 ----
    def tick(self, now=None):
        """由地面主循环定期调用；返回 True 表示本轮执行了去下一个资源点的动作。"""
        now = time.monotonic() if now is None else now
        if now < self.next_check:
            return False
        strategy = getattr(self.bot, 'strategy', None)
        if strategy is None or not getattr(strategy, 'resource_walk', False):
            return False
        mode = strategy.resource_fallback_mode
        if mode == RESOURCE_FALLBACK_OFF:
            return False
        self.next_check = now + self.interval
        if self._stopped():
            return False
        points = list(getattr(self.bot, 'target_points', None) or [])
        if not points:
            return False

        img, info = self._map_open()
        if img is None or info is None:
            print('补点：未能打开大地图，等待下一轮。')
            return False
        player = find_player_centroid(img, MAP_ROI)
        map_x, map_y = info.get('map_offset', (0, 0))
        self._close_map()
        self.last_player = player
        ref = None
        if player is not None:
            ref = (float(player[0]) - float(map_x), float(player[1]) - float(map_y))
        inventory_empty = False
        if mode == 'empty_only':
            inventory_empty = self.inventory_empty()
            if inventory_empty is None or not inventory_empty:
                return False            # 读不到背包或背包有东西：不补点
        target = choose_next_point(points, self.executed, ref, mode, inventory_empty=inventory_empty)
        if target is None:
            return False
        self.last_target = target
        img, info = self._map_open()
        if img is None or info is None:
            print('补点：标注目标时未能打开大地图，等待下一轮。')
            return False
        try:
            self._mark_target(info, target)
        finally:
            self._close_map()
        self._align(info)
        self._run()
        self.executed.add(target.get('id'))
        print(f"补点：已到达 {target.get('name', target.get('id'))}（{len(self.executed)}/{len(points)}）")
        return True

    def _mark_target(self, info, target):
        map_x, map_y = info.get('map_offset', (0, 0))
        vx, vy = target['x'] + map_x, target['y'] + map_y
        x, y = self.bot.virtual_to_real_screen(vx, vy, info)
        if x is None or y is None:
            return
        self.bot._human_click(x, y, button='right')
        self._wait(0.4)

    def _align(self, info):
        self._wait(0.3)
        self.bot.compass_align(info)

    def _run(self):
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

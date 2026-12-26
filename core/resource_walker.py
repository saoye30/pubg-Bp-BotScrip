# -*- coding: utf-8 -*-
"""资源点连走 + 空包/强制补点（按原版 _phase_walk_resource_points 的思路复刻）。

每轮：
  1) 按补点规则决定是否开图，等待地图识别成功；
  2) 读当前已执行点位集合（本局内），按 `choose_next_point` 选离玩家最近的未执行点位；
     - 回退模式 off        ：不补点（不走路）
     - 回退模式 empty_only ：只有确认背包为空（无主武器且附近无物品）才继续去下一点
     - 回退模式 force_next ：不检查背包，到点后继续去最近的未执行点位
  3) 在地图上右键标出该点位 → 关图 → 罗盘对准 → Shift+W 跑一段 → 停步；
  4) 记该点已执行，下一轮继续选点，直到没有未执行点位。

坐标：点位是 MAP_SIZE（1080）地图像素坐标；点击时换算为虚拟客户区（加 map_offset）再换屏幕。
空包补点只使用主循环在进屋搜索后提供的结果，成功补点后需重新确认。
"""
from __future__ import annotations

import time

from core.ground import damage_flash, run_with_obstacles

from core import humanize
from core.circle import MAP_ROI, find_player_centroid
from core.display import map_to_virtual, map_view
from core.inventory import Inventory
from core.strategy import RESOURCE_FALLBACK_EMPTY_ONLY, RESOURCE_FALLBACK_OFF, choose_next_point

WALK_INTERVAL = 3.0
MAP_OPEN_TIMEOUT = 4.0
WALK_SECONDS = 15.0
BRAKE_SECONDS = 0.18


class ResourceWalker:
    def __init__(self, bot, *, interval=WALK_INTERVAL, run_seconds=WALK_SECONDS):
        self.bot = bot
        self.interval = interval
        self.run_seconds = run_seconds
        self.reset()

    # ---- 基础封装 ----
    def _stopped(self):
        return self.bot.check_interrupt() or not self.bot._ground_input_allowed()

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
        if not self._stopped():
            self._toggle_map()
            self._wait(0.3)

    def _set_move(self, key, state):
        if getattr(self.bot, '_ground_keys', None) is not None:
            self.bot._set_ground_key(key, state)
        elif state:
            self.bot.human_key_tap(key)

    def reset(self):
        self.screen_changed = False
        self.hit_on_map = False
        self._empty_confirmed = False
        self.executed = set()
        self.last_target = None
        self.last_player = None
        self.next_check = 0.0

    def mark_executed(self, point_id):
        if point_id is not None:
            self.executed.add(point_id)

    def record_inventory(self, inv: Inventory | None) -> None:
        """记录最近一次进屋搜索结果；未确认或非空时撤销空包补点。"""
        self._empty_confirmed = inv is not None and not inv.weapon_conflict and inv.equipped is None and not inv.nearby

    # ---- 主入口 ----
    def tick(self, now=None):
        """由地面主循环定期调用；返回 True 表示本轮执行了去下一个资源点的动作。"""
        self.screen_changed = False
        self.hit_on_map = False
        strategy = getattr(self.bot, 'strategy', None)
        if strategy is None or not getattr(strategy, 'resource_walk', False):
            return False
        mode = strategy.resource_fallback_mode
        if mode == RESOURCE_FALLBACK_OFF:
            return False
        if mode == RESOURCE_FALLBACK_EMPTY_ONLY and not self._empty_confirmed:
            return False
        now = time.monotonic() if now is None else now
        if now < self.next_check:
            return False
        started = time.monotonic()
        try:
            return self._check_points(mode)
        finally:
            self.next_check = now + (time.monotonic() - started) + self.interval

    def _check_points(self, mode):
        points = list(getattr(self.bot, 'target_points', None) or [])
        if not any(p['id'] not in self.executed for p in points):
            return False
        if self._stopped():
            return False

        # 定位和标点使用同一张地图，避免两次开关地图之间坐标失效。
        # 空地步行可能仍按着前进和斜向键，不能在大地图遮挡视野时继续移动。
        if getattr(self.bot, '_ground_keys', None) is not None:
            self.bot.ensure_keys_released()
        self.screen_changed = True
        img, info = self._map_open()
        if img is None or info is None:
            print('补点：未能打开大地图，等待下一轮。')
            return False
        try:
            if getattr(self.bot, 'solo_enabled', False) and damage_flash(img):
                self.hit_on_map = True
                return False
            player = self.last_player = find_player_centroid(map_view(img, info), MAP_ROI)
            if player is None or self._stopped():
                return False
            map_x, map_y = info['map_offset']
            ref = (player[0] - map_x, player[1] - map_y)
            target = choose_next_point(points, self.executed, ref, mode, inventory_empty=self._empty_confirmed)
            if target is None or not self._mark_target(info, target):
                return False
        finally:
            self._close_map()
        if self._stopped() or not self.bot.compass_align(info) or not self._run():
            return False
        self.last_target = target
        self.mark_executed(target['id'])
        self._empty_confirmed = False
        print(f"补点：已执行 {target.get('name', target['id'])}（{len(self.executed)}/{len(points)}）")
        return True

    def _mark_target(self, info, target):
        map_x, map_y = info['map_offset']
        point = map_to_virtual(info, target['x'] + map_x, target['y'] + map_y)
        x, y = self.bot.virtual_to_real_screen(*point, info)
        if x is None or y is None or self._stopped():
            return False
        return self.bot._map_right_click(x, y) and self._wait(0.4)

    def _run(self):
        return (run_with_obstacles(self.bot, self._set_move, self.run_seconds)
                and self._wait(BRAKE_SECONDS) and not self._stopped())

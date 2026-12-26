# -*- coding: utf-8 -*-
"""安全区跑圈流程（按原版 _phase_circle_safe_zone_loop 的思路，接在现有地面流程里）。

每轮：
  1) 按 M 开大地图，等 `naozhong.png` 出现；
  2) 识别白圈（RANSAC）与玩家黄点（唯一实心图标）；
  3) 圈内 -> 关图等待；圈外且满足进圈方式/阶段/确认次数 -> 算进圈终点；
  4) 标点关图后，留守状态交给地面逻辑寻门；普通导航则起身、对准、跑动和蹲下。
玩家识别与房区导航共用同一套规则。
"""
from __future__ import annotations

import math
import time

from core.ground import damage_flash, run_with_obstacles

from core import humanize
from core.display import map_to_virtual, map_view
from core.circle import (MAP_ROI, decide, find_player_centroid, find_safe_zone_circle, load_phase_templates,
                         phase_from_template)

CHECK_INTERVAL = 8.0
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
        self.screen_changed = False
        self.hit_on_map = False
        self.next_check = 0.0
        self.outside = 0
        self.last_phase = None
        self.last_decision = None
        self.last_waypoint = None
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
        return self.bot.check_interrupt() or not self.bot._ground_input_allowed()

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
        if not self._stopped():
            self._toggle_map()
            self._wait(0.3)

    def _set_move(self, key, state):
        if getattr(self.bot, '_ground_keys', None) is not None:
            self.bot._set_ground_key(key, state)
        elif state:
            self.bot.human_key_tap(key)

    # ---- 主入口 ----
    def tick(self, now=None, *, shelter=False):
        """由地面主循环定期调用；返回 True 表示本轮执行了进圈动作。"""
        now = time.monotonic() if now is None else now
        self.screen_changed = False
        self.hit_on_map = False
        if now < self.next_check:
            return False
        strategy = getattr(self.bot, 'strategy', None)
        if strategy is None or not getattr(strategy, 'circle_loop', True):
            return False
        interval = max(self.interval, 8) if shelter else self.interval
        started = time.monotonic()
        try:
            return self._check_circle(strategy, shelter)
        finally:
            # 截图、识别和关图耗时不能吃掉冷却，否则慢机器刚关图就会再开。
            self.next_check = now + (time.monotonic() - started) + interval

    def _check_circle(self, strategy, shelter):
        if self._stopped():
            return False

        # 空地步行可能仍按着前进和斜向键，不能在大地图遮挡视野时继续移动。
        if getattr(self.bot, '_ground_keys', None) is not None:
            self.bot.ensure_keys_released()
        self.screen_changed = True
        img, info = self._map_open()
        if img is None:
            self.outside = 0
            print('跑圈：未能打开大地图，等待下一轮。')
            return False
        try:
            if getattr(self.bot, 'solo_enabled', False) and damage_flash(img):
                self.hit_on_map = True
                self.outside = 0
                return False
            marked = self._scan_and_mark(img, info, strategy, shelter)
        except Exception:
            self.outside = 0
            raise
        finally:
            self._close_map()
        if not marked or self._stopped():
            return False
        if shelter:
            self.outside = 0
            return True  # 地面状态机先找出口，不能对着关好的门直接跑。
        self._stand_up()
        if not self._align(info) or not self._run():
            return False
        self.outside = 0
        return True

    def _scan_and_mark(self, img, info, strategy, shelter):
        corrected = map_view(img, info)
        circle = find_safe_zone_circle(corrected, MAP_ROI)
        player = find_player_centroid(corrected, MAP_ROI)
        phase = None if shelter else phase_from_template(img, PHASE_ROI, self._templates())
        self.last_circle, self.last_player, self.last_phase = circle, player, phase
        if circle is None or player is None:
            self.outside = 0
            print('跑圈：未识别到安全区或玩家，关闭地图等待下一轮。')
            return False

        self.outside = self.outside + 1 if not circle.contains(player) else 0
        decision = self.last_decision = decide(
            circle, player, entry_mode=('持续进圈' if shelter and strategy.circle_entry_mode != '原地等死'
                                        else strategy.circle_entry_mode),
            target_mode=strategy.circle_target_mode, phase=phase, outside_count=self.outside)
        if decision.action != 'run' or decision.target is None:
            if decision.action == 'die':
                print(f'跑圈：{decision.reason}，留在原地。')
            return False

        print(f'跑圈：{decision.reason}')
        target = decision.target
        if shelter:
            mx, my = info['map_offset']
            houses = [(mx + p['x'], my + p['y']) for p in self.bot.target_points if p.get('kind') == 'house']
            target = min((xy for xy in houses if circle.contains(xy, -12)),
                         key=lambda xy: math.dist(player, xy), default=target)
        if self._stopped() or not self._mark_target(info, target):
            return False
        # 留给地面导航的必须是实际点击的区域标（守房转移时可能不是原决策点）。
        mx, my = info['map_offset']
        self.last_waypoint = (round(target[0] - mx), round(target[1] - my))
        return True

    def _mark_target(self, info, target):
        """地图还开着：把进圈终点右键标出来（坐标是 1920×1080 虚拟客户区）。"""
        x, y = self.bot.virtual_to_real_screen(*map_to_virtual(info, *target), info)
        if x is None or y is None or self._stopped() or not self.bot._ground_input_allowed():
            return False
        return self.bot._map_right_click(x, y) and self._wait(.4)

    def _stand_up(self):
        # 原版 circle_stand_up_before_run：先空格起身
        self.bot._ground_press('space')
        self._wait(0.3)

    def _align(self, info):
        """关图后用罗盘把标点方向对准正前方。"""
        self._wait(0.3)
        return self.bot.compass_align(info)

    def _run(self):
        if not run_with_obstacles(self.bot, self._set_move, self.run_seconds):
            return False
        self._wait(BRAKE_SECONDS)
        self.bot._ground_press('c')
        return self._wait(.3)

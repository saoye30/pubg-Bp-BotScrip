# -*- coding: utf-8 -*-
"""开局前的大厅基础设置（按原版 flow.phases._phase_pre_start_setup 的思路复刻）。

在检测到大厅（start_btn）后、双击开始匹配前，按「细节设置」点击：
  普通：模式 → 人称 → 队伍（仅普通模式可自选，否则单四）→ 地图切换
  竞技：模式 → 人称 → 单四
  街机：模式
坐标使用原版 pre_start_click_points（1920×1080 虚拟客户区），换算到真实客户区后点击。
"""
from __future__ import annotations

import time

from core import humanize
from core.strategy import pre_start_clicks

MODE_CLICK_WAIT = 1.2
CLICK_WAIT = 0.3


class PreStartSetup:
    def __init__(self, bot):
        self.bot = bot

    def _click_virtual(self, info, x, y):
        win_x, win_y = info['screen_pos']
        bor_x, bor_y = info['border']
        real_w, real_h = info['real_client_size']
        self.bot._human_click(int(win_x + bor_x + x * real_w / 1920.0),
                              int(win_y + bor_y + y * real_h / 1080.0))

    def _stopped(self):
        return bool(self.bot.check_interrupt())

    def run(self, info):
        """返回 True=已按设置点击；False=被中断或没有设置。"""
        strategy = getattr(self.bot, 'strategy', None)
        if strategy is None or info is None:
            return False
        clicks = pre_start_clicks(strategy)
        if not clicks:
            return False
        print(f'开局设置：{strategy.mode_label} · {strategy.perspective} · 队伍 {strategy.team_play_mode}')
        for label, (x, y) in clicks:
            if self._stopped():
                return False
            self._click_virtual(info, x, y)
            self.bot._human_react()
            time.sleep(humanize.lognormal_delay(
                MODE_CLICK_WAIT if label.endswith('模式') else CLICK_WAIT, 0.25, 0.15, 1.8))
        return True

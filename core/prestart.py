"""大厅模式由视觉确认后，按细节设置选择人称、队伍和地图。"""
from __future__ import annotations

import time

from core import humanize
from core.display import screen_point
from core.strategy import pre_start_clicks

MODE_CLICK_WAIT = 1.2
CLICK_WAIT = 0.3


class PreStartSetup:
    def __init__(self, bot):
        self.bot = bot

    def _click_virtual(self, info, x, y):
        return self.bot._human_click(*screen_point(info, x, y)) is not False

    def _stopped(self):
        return bool(self.bot.check_interrupt())

    def run(self, info, *, frame=None):
        """返回 True=已按设置点击；False=被中断或没有设置；None=需重新截图。

        顶部模式由大厅视觉同步流程负责；这里不再使用旧的固定模式坐标，
        避免游戏停在训练页时误点到别的标签。这里只处理模式内的人称、队伍和地图。
        """
        strategy = getattr(self.bot, 'strategy', None)
        if strategy is None or info is None:
            return False
        clicks = pre_start_clicks(strategy)
        print(f'开局设置：{strategy.mode_label} · 人称 {strategy.perspective} · 队伍 {strategy.team_play_mode}')
        for index, (label, (x, y)) in enumerate(clicks):
            if self._stopped():
                return False
            if index or frame is None:
                frame, info = self.bot.capture_game_screen()
                if frame is None or info is None:
                    return None
            tabs = self.bot.mode_vision.detect(frame, info)
            if not tabs or tabs.selected != strategy.mode_key:
                return None
            if not self._click_virtual(info, x, y):
                return False
            self.bot._human_react()
            time.sleep(humanize.lognormal_delay(
                MODE_CLICK_WAIT if label.endswith('模式') else CLICK_WAIT, 0.25, 0.15, 1.8))
        return True

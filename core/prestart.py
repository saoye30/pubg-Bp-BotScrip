"""大厅模式由视觉确认后，按细节设置选择人称、队伍和地图。"""
from __future__ import annotations

from core import humanize
from core.display import screen_point
from core.lobby import read_map_name
from core.strategy import PRE_START_CLICK_POINTS, pre_start_clicks
from core.task_plan import MAP_CODES

MODE_CLICK_WAIT = 1.2
CLICK_WAIT = 0.3


class PreStartSetup:
    def __init__(self, bot):
        self.bot = bot

    def _click_virtual(self, info, x, y):
        return self.bot._human_click(*screen_point(info, x, y)) is not False

    def _stopped(self):
        return (self.bot.check_interrupt() or getattr(self.bot, 'stop_after_match', False)
                or not self.bot._ground_input_allowed())

    def _map_available(self, frame, info):
        tabs = self.bot.mode_vision.detect(frame, info)
        return (tabs and tabs.selected == 'normal'
                and self.bot._lobby_button(frame)[0] in ('start', 'ready'))

    def _resolve_switch(self, frame, info):
        # 鼠标已移到右侧按钮：必须仍是同一张非目标地图，且没有进入队列。
        if not self._map_available(frame, info):
            return None
        name = read_map_name(frame)
        if not name or name == self.bot.strategy.map_name or self._stopped():
            return None
        return name, PRE_START_CLICK_POINTS['normal_map_switch']

    def _select_map(self, target):
        if target not in MAP_CODES:
            raise RuntimeError('目标地图无效，请检查任务计划。')
        visited = set()
        last_clicked = None
        while True:
            previous = None
            for attempt in range(6):
                if attempt and not self.bot._wait_while_running(.25):
                    return False
                if self._stopped():
                    return False
                frame, info = self.bot.capture_game_screen()
                if frame is None or info is None or not self._map_available(frame, info):
                    return None
                name = read_map_name(frame)
                if self._stopped():
                    return False
                # 切图动画期间可能仍显示旧标题，不能把它当成再次点击的依据。
                if name and name == previous and name != last_clicked:
                    break
                previous = name
            else:
                if last_clicked and previous == last_clicked:
                    raise RuntimeError(f'切换后仍显示「{last_clicked}」，不重复点击，请检查大厅地图。')
                raise RuntimeError('无法确认大厅地图名，请检查地图栏和 Windows 简体中文 OCR 语言包。')

            if name == target:
                print(f'大厅地图：已确认「{target}」，无需切换。')
                return True
            if name in visited:
                raise RuntimeError(f'地图已轮换一圈，未找到「{target}」，请检查本期可选地图。')
            action = name, PRE_START_CLICK_POINTS['normal_map_switch']
            if not self.bot._click_verified_action(action, info, self._resolve_switch):
                return None
            print(f'大厅地图：当前「{name}」，目标「{target}」，已切换一次，等待复核。')
            visited.add(name)
            last_clicked = name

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
            delay = humanize.lognormal_delay(
                MODE_CLICK_WAIT if label.endswith('模式') else CLICK_WAIT, 0.25, 0.15, 1.8)
            if not self.bot._wait_while_running(delay):
                return False
        return self._select_map(strategy.map_name) if strategy.normal_mode else True

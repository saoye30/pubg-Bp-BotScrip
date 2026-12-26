"""大厅模式由视觉确认后，按细节设置选择人称、队伍和地图。"""
from __future__ import annotations

from core import humanize
from core.display import screen_point
from core.lobby import map_switch_visible, read_map_name
from core.strategy import PRE_START_CLICK_POINTS, pre_start_clicks
from core.task_plan import MAP_CODES

MODE_CLICK_WAIT = 1.2
CLICK_WAIT = 0.3
UNKNOWN_MAP = '未识别地图'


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

    @staticmethod
    def _map_label(frame):
        name = read_map_name(frame)
        if not name and map_switch_visible(frame):
            return UNKNOWN_MAP
        return name

    def _select_map(self, target):
        if target not in MAP_CODES:
            raise RuntimeError('目标地图无效，请检查任务计划。')
        visited = set()
        last_clicked = None
        generation = getattr(self.bot, '_pause_generation', 0)

        def interrupted():
            return self._stopped() or generation != getattr(self.bot, '_pause_generation', 0)

        def resolve_switch(frame, info):
            # 悬停后重新核对目标、队列及暂停状态，不在恢复后补点旧坐标。
            if not self._map_available(frame, info):
                return None
            current = self._map_label(frame)
            if not current or current == target or interrupted():
                return None
            return current, PRE_START_CLICK_POINTS['normal_map_switch']

        while True:
            previous, streak = None, 0
            for attempt in range(6):
                if attempt and not self.bot._wait_while_running(.25):
                    return False
                if interrupted():
                    return False
                frame, info = self.bot.capture_game_screen()
                if frame is None or info is None or not self._map_available(frame, info):
                    return None
                name = self._map_label(frame)
                if interrupted():
                    return False
                streak = streak + 1 if name == previous else 1
                previous = name
                # 连续两帧确认标题；文字未知时须连续三帧看清双箭头。旧标题多等两帧再重试。
                needed = 4 if name == last_clicked else 3 if name == UNKNOWN_MAP else 2
                if name and streak >= needed:
                    break
            else:
                print('大厅地图：未能稳定确认标题或切换按钮，暂不点击，重新检查大厅。')
                return None

            if name == target:
                print(f'大厅地图：已确认「{target}」，停止切换。')
                return True
            action = name, PRE_START_CLICK_POINTS['normal_map_switch']
            if not self.bot._click_verified_action(action, info, resolve_switch):
                return None
            repeated = name in visited
            if repeated:
                visited.clear()
                print(f'大厅地图：再次看到「{name}」，尚未找到「{target}」，放慢切换并继续查找。')
            else:
                print(f'大厅地图：当前「{name}」，目标「{target}」，已向右切换一次，等待复核。')
            visited.add(name)
            last_clicked = name
            if not self.bot._wait_while_running(2.0 if repeated else .6):
                return False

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

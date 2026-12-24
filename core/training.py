"""F8 中文大厅、训练物品刷新器和训练岛 HUD 识别。"""
import cv2
import numpy as np

from core.display import match_hud_template


class TrainingVision:
    def __init__(self, load):
        self.templates = {}
        for name in ('training_tab', 'training_mode', 'training_start', 'training_spawner',
                     'training_rifles', 'training_m416', 'training_m416_icon', 'training_count_zero',
                     'training_count_one', 'training_hint', 'training_joined', 'training_time',
                     'landed', 'damage_first_person'):
            image = load(name + '.png')
            if image is not None and np.ptp(image):
                self.templates[name] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def _match(self, frame, info, name, rect, threshold=.80):
        return match_hud_template(frame, info, self.templates.get(name), rect, threshold)

    def lobby_action(self, frame, info):
        """返回动作和虚拟坐标；未确认时不回退到固定坐标或通用开始按钮。"""
        tab = self._match(frame, info, 'training_tab', (880, 50, 1380, 190))
        if not tab:
            return None
        x, y, w, h = tab
        # 仅悬停也可能使文字变亮；选中时文字下方还有一条细横线。
        label = frame[y-h//2:y+h//2, x-w//2:x+w//2]
        line = frame[y+round(.58*h):y+round(1.05*h), x-w//3:x+w//3].mean(axis=(1, 2))
        brightness = np.percentile(label, 95)
        if brightness < 110:
            return None
        if brightness < 185 or line.max() - np.median(line) < 24:
            return 'tab', (x, y)
        return self.training_card(frame, info)

    def training_card(self, frame, info):
        """训练卡片和紫色开始按钮共同证明空闲，不依赖标签下划线。"""
        mode = self._match(frame, info, 'training_mode', (35, 575, 520, 935))
        start = self._match(frame, info, 'training_start', (35, 800, 550, 1060))
        if not mode or not start:
            return None
        x, y, w, h = start
        if abs(x - mode[0]) > w or not 3*h < y - mode[1] < 7*h:
            return None
        # 文字相同的普通匹配按钮是黄色；灰色禁用和取消匹配也不能点。
        button = frame[y-h//2:y+h//2, x-w//2:x+w//2]
        purple = cv2.inRange(cv2.cvtColor(button, cv2.COLOR_BGR2HSV), (120, 65, 135), (160, 255, 255))
        if cv2.countNonZero(purple) > .35 * purple.size:
            return 'start', (x, y)
        return None

    def item_action(self, frame, info, *, require_hover=False):
        """同一行在鼠标悬停时反色；只查武器栏，不把右侧说明框当按钮。"""
        if not self.item_open(frame, info):
            return None
        rifles = self._match(frame, info, 'training_rifles', (0, 55, 570, 500), .70)
        template = self.templates.get('training_m416')
        if template is None:
            return None
        # 常规布局下 M416 为第四行，中心相对分类标题 (+109,+148)。
        # 根据实际匹配到的标题大小缩放范围，排除下方的武器提示卡。
        rect = (0, 80, 570, 700)
        if rifles:
            x, y, w, h = rifles
            rect = (x + round(.7 * w), y + round(5.1 * h), x + round(1.95 * w), y + round(6.75 * h))
        # 点击前要求游戏实际显示白底黑字，不能只检查 Windows 鼠标位置。
        inverse = cv2.bitwise_not(template)
        for pattern in ((inverse,) if require_hover else (template, inverse)):
            match = match_hud_template(frame, info, pattern, rect, .70)
            if match:
                x, y, w, h = match
                if require_hover and np.median(frame[y-h//2:y+h//2, x-w//2:x+w//2]) < 175:
                    continue
                return 'm416', match[:2]
        if rifles and not require_hover:
            return 'rifles', rifles[:2]
        return None

    def item_count(self, frame, info):
        """仅识别刷新器 0/200、1/200 的不同前缀，未知值不当成空包。"""
        rect = (1430, 460, 1920, 850)
        if self._match(frame, info, 'training_count_zero', rect, .80):
            return 0
        if self._match(frame, info, 'training_count_one', rect, .80):
            return 1
        return None

    def rifle_visible(self, frame, info):
        # 只查右下武器栏；左侧悬停说明卡的枪械插图不是装备证据。
        return self._match(frame, info, 'training_m416_icon', (1420, 835, 1920, 1080), .82) is not None

    def item_open(self, frame, info):
        return self._match(frame, info, 'training_spawner', (0, 0, 760, 620), .70) is not None

    def island_hud(self, frame, info):
        # 直接从训练场启动必须有两处专属证据，普通对局也会显示站姿。
        return bool(self._match(frame, info, 'training_joined', (1480, 0, 1920, 170), .80)
                    and (self._match(frame, info, 'training_hint', (1450, 300, 1920, 890), .75)
                         or self._match(frame, info, 'training_time', (1280, 0, 1870, 170), .80)))

    def standing(self, frame, info):
        if self.island_hud(frame, info):
            return not self.item_open(frame, info)
        return any(self._match(frame, info, name, (460, 875, 930, 1070), .76)
                   for name in ('landed', 'damage_first_person'))

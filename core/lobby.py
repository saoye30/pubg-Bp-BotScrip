"""简体中文大厅：定位模式栏，区分悬停与选中，不依赖当前模式的开始按钮。"""
from dataclasses import dataclass

import cv2
import numpy as np

from core.display import match_hud_template
from core.strategy import GAME_MODE_LABELS
from core.task_plan import MAP_CODES


MODE_LABELS = {**GAME_MODE_LABELS, 'training': '训练', 'labs': '蓝圈实验室', 'custom': '自定义'}

# 轮换栏还可能出现没有本地点位的地图；只接受完整名称，不猜测残缺文字。
LOBBY_MAPS = set(MAP_CODES) | {'快速加入', '随机地图', '帝斯顿', '卡拉金', '帕拉莫', '褐湾'}


def read_map_name(frame):
    """只读取普通模式左右切换按钮之间的单行标题，避开下方轮换指示线。"""
    if not isinstance(frame, np.ndarray) or frame.shape[:2] != (1080, 1920):
        return None
    from core.screen_ocr import chunks_for, read_words
    title = frame[713:746, 125:340]
    if not title.any():
        return None
    words = read_words(cv2.resize(title, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
    if not words:
        return None
    labels = [chunk[-1] for chunk in chunks_for(words[0])]
    if len(labels) != 1:
        return None
    # 录屏中「快速加入」被稳定读作「快逸加入」。只纠正这个非目标选项，不模糊匹配地图名。
    name = '快速加入' if labels[0] == '快逸加入' else labels[0]
    return name if name in LOBBY_MAPS else None


def map_switch_visible(frame):
    """标题无法识别时，核实地图栏左右两端的方向和形状，不能只凭固定坐标点击。"""
    if not isinstance(frame, np.ndarray) or frame.shape[:2] != (1080, 1920):
        return False
    arrow = np.zeros((23, 15), np.uint8)
    cv2.polylines(arrow, [np.array([(3, 3), (11, 11), (3, 19)], np.int32)], False, 255, 2, cv2.LINE_AA)
    for x, template in ((84, cv2.flip(arrow, 1)), (380, arrow)):
        patch = cv2.cvtColor(frame[717:750, x-14:x+14], cv2.COLOR_BGR2GRAY)
        if np.ptp(patch) < 60 or cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED).max() < .65:
            return False
    return True


@dataclass(frozen=True)
class LobbyTabs:
    selected: str | None
    points: dict[str, tuple[int, int]]

    def switch_to(self, target):
        if self.selected and self.selected != target and target in self.points:
            return target, self.points[target]
        return None


class LobbyModeVision:
    def __init__(self, load):
        self.templates = {}
        for mode in MODE_LABELS:
            image = load(mode + '_tab.png')
            if image is not None and np.ptp(image):
                self.templates[mode] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def detect(self, frame, info):
        points, selected = {}, []
        for mode, template in self.templates.items():
            match = match_hud_template(frame, info, template, (480, 50, 1440, 180), .76)
            if not match:
                continue
            x, y, w, h = match
            label = frame[y-h//2:y+h//2, x-w//2:x+w//2]
            brightness = np.percentile(label, 95)
            if brightness < 105:
                continue
            points[mode] = x, y
            # 悬停也能让文字变白，只有选中才在文字下面显示细线。
            line = frame[y+round(.58*h):y+round(1.05*h), x-w//3:x+w//3].mean(axis=(1, 2))
            if brightness >= 180 and line.max() - np.median(line) >= 24:
                selected.append(mode)
        if not points:
            return None
        # 单个标签只能说明可能在大厅，不能据此发送点击。
        same_row = max(y for x, y in points.values()) - min(y for x, y in points.values()) <= 6
        confirmed = len(points) >= 2 and same_row and len(selected) == 1
        return LobbyTabs(selected[0] if confirmed else None, points)


def ready_status(frame):
    """仅检查大厅左下角的准备区域，不能将「取消准备」中的准备当成可点按钮。"""
    if not isinstance(frame, np.ndarray) or frame.shape[:2] != (1080, 1920):
        return None, None
    from core.screen_ocr import read_words, chunks_for
    roi = frame[850:1060, :485]
    if not roi.any():
        return None, None
    words = read_words(roi, restore=True)
    if not words:
        return None, None
    candidate = None
    for rows in words:
        for x, y, right, bottom, text in chunks_for(rows):
            label = text.upper().replace(' ', '')
            if any(key in label for key in ('取消', '已准备', '匹配中', '正在匹配', '等待队', 'CANCEL', 'MATCHING')):
                return 'waiting', None
            if label in ('准备', 'F准备', 'READY', 'FREADY', '开始', 'F开始', 'START', 'FSTART'):
                candidate = (round((x + right)/2), 850 + round((y + bottom)/2))
    return ('ready', candidate) if candidate else (None, None)

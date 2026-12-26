"""靶场小地图：只在能区分玩家圆点和唯一黄标时测距。"""
import math

import cv2
import numpy as np

from core.map_vision import player_position


def _yellow(image):
    return cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (21, 135, 135), (36, 255, 255))


def is_yellow_pin(component, templates) -> bool:
    """输入裁紧的单个黄色连通域二维掩码，核验空心、尖尾和模板轮廓。"""
    h, w = component.shape
    if w < 7 or not 1.1*w <= h <= 1.8*w:
        return False
    pin = component != 0
    third = w // 3
    ring = pin[h//4:h//2]
    tail = pin[-2:]
    if (ring[:, third:-third].mean() > .2 or not ring[:, :third].any() or not ring[:, -third:].any()
            or not tail[:, third:-third].any() or tail[:, :third].any() or tail[:, -third:].any()):
        return False

    # 只比较可见黄边的交并比，避免模板背景、透明像素和地图纹理主导匹配。
    for item in templates:
        shape = _yellow(item['template'])
        if item['mask'] is not None:
            shape[item['mask'] == 0] = 0
        x, y, tw, th = cv2.boundingRect(shape)
        if tw and th:
            model = cv2.resize(shape[y:y+th, x:x+tw], (w, h)) > 127
            if np.count_nonzero(pin & model) >= .60 * np.count_nonzero(pin | model):
                return True
    return False


def training_radar_distance(frame, templates) -> float | None:
    """返回 1920×1080 BGR 画面中玩家中心到黄标中心的像素距离。"""
    offset = training_radar_offset(frame, templates)
    return math.hypot(*offset) if offset is not None else None


def training_radar_offset(frame, templates, *, roof=False):
    """跟标用图标中心，绕楼的方位需要用指向屋顶的尖端。"""
    if frame is None or frame.shape != (1080, 1920, 3) or not templates:
        return None
    # 右下角只是搜索范围，不能把搜索框中心当成玩家位置。
    roi = frame[-480:, -480:]
    player = player_position(roi)
    if player is None:
        return None
    mask = _yellow(roi)
    px, py = map(round, player)
    # 圆点中心允许少量遮挡，但不能把粗空心环当成玩家。
    core = mask[py-3:py+4, px-3:px+4]
    if (core != 0).mean() < .60:
        # 已核验的十字切分圆盘，中心亮黄面积可能不足六成；只允许闭合细缝，仍拒绝空心环。
        patch = mask[py-5:py+6, px-5:px+6]
        closed = cv2.morphologyEx(patch, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        if not closed[2:-2, 2:-2].all():
            return None

    target = None
    for center, tip in _pins(mask, templates):
        # 以玩家为中心的小地图不可能向左、向上延伸得比右、下屏幕边缘更远。
        if abs(center[0] - px) > mask.shape[1] - px or abs(center[1] - py) > mask.shape[0] - py:
            continue
        if target is not None:
            return None
        target = tip if roof else center
    if target is not None:
        return target[0] - player[0], target[1] - player[1]


def _pins(mask, templates):
    """小地图以图标中心测距，全图以尖端复核实际落点。"""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if 7 <= w <= 25 and 10 <= h <= 32 and is_yellow_pin(labels[y:y+h, x:x+w] == i, templates):
            yield (x + w//2, y + h//2), (x + w//2, y + h - 1)


def pin_at_roof(image, anchor, templates, *, scale=1.):
    x, y = anchor
    left, top = max(0, x-24), max(0, y-38)
    mask = _yellow(image[top:y+10, left:x+25])
    tips = [tip for _, tip in _pins(mask, templates)]
    # 高倍图配准误差会随倍率放大，允许一个底图像素，最多 6 个画面像素；全图仍为 4。
    tolerance = min(6, max(4, scale))
    return len(tips) == 1 and math.dist(tips[0], (x-left, y-top)) <= tolerance

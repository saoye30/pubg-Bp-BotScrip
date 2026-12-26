"""从大地图估计有限航段，按归一化游戏画面的飞行仪表确认落地。"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from core.combat_hud import ground_hud_visible, health_panel_visible


def _binary(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)[1]


class LandingDetector:
    """一次俯冲的仪表状态；中断只清空连续帧，不丢失曾看见飞行仪表的记录。"""
    THRESHOLD = .50
    REQUIRED_FRAMES = 3

    def __init__(self, altitude, speed):
        self.altitude = _binary(altitude) if altitude is not None else None
        self.speed = _binary(speed) if speed is not None else None
        self.seen_flight = False
        self.streak = 0
        self.scores = None

    def interrupt(self):
        self.streak = 0
        self.scores = None

    @staticmethod
    def _score(region, template):
        if template is None:
            return 0.
        result = cv2.matchTemplate(_binary(region), template, cv2.TM_CCOEFF_NORMED)
        return float(result.max())

    def update(self, frame):
        if not isinstance(frame, np.ndarray) or frame.shape != (1080, 1920, 3) or frame.dtype != np.uint8:
            self.interrupt()
            return False
        # 只在各自的仪表区域查找；右侧小地图快捷键提示不属于飞行仪表。
        altitude = self._score(frame[670:770, 400:600], self.altitude)
        speed = self._score(frame[495:590, 1360:1550], self.speed)
        self.scores = altitude, speed
        if max(self.scores) >= self.THRESHOLD:
            self.seen_flight = True
            self.streak = 0
        else:
            # 未见过飞行仪表时，必须额外看到地面姿态，不能仅凭血条判断。
            visible = health_panel_visible(frame) if self.seen_flight else ground_hud_visible(frame)
            self.streak = self.streak + 1 if visible else 0
        return self.streak >= self.REQUIRED_FRAMES


@dataclass(frozen=True)
class FlightSegment:
    start: tuple[float, float]
    end: tuple[float, float]

    def distance(self, x, y):
        ax, ay = self.start
        dx, dy = self.end[0] - ax, self.end[1] - ay
        length_sq = dx * dx + dy * dy
        if not length_sq:
            return math.hypot(x - ax, y - ay)
        t = ((x - ax) * dx + (y - ay) * dy) / length_sq
        t = min(1., max(0., t))
        return math.hypot(x - ax - t * dx, y - ay - t * dy)


def detect_flight_segment(image):
    if image is None or not image.size or image.ndim != 3 or image.shape[2] != 3:
        return None
    # 输入是 BGR；有意按 RGB 解读，把红色的色相中心从 0 移到 120。
    # 原先跨边界的 [170,179] 与 [0,8] 变为连续 [112,130]，只需一次全图筛选。
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    red = cv2.inRange(hsv, (112, 100, 100), (130, 255, 255))
    # 排除无航线和大片红色遮挡，限制霍夫累积器的工作量。
    if not 50 < cv2.countNonZero(red) < red.size * .04:
        return None
    x, y, w, h = cv2.boundingRect(red)
    if math.hypot(w, h) < 400:
        return None
    pixels = cv2.findNonZero(red[y:y+h, x:x+w]).reshape(-1, 2)
    pixels += (x, y)
    # 在 1/3 尺寸上投票。只缩放稀疏红点，避免细线被插值抹去；原图像素用于精拟合。
    coarse = np.zeros(((red.shape[0] + 2) // 3, (red.shape[1] + 2) // 3), np.uint8)
    coarse[pixels[:, 1] // 3, pixels[:, 0] // 3] = 255
    lines = cv2.HoughLinesP(coarse, 1, np.pi / 360, threshold=24, minLineLength=80, maxLineGap=40)
    if lines is None:
        return None
    points = pixels.astype(np.float32)
    candidates = lines.reshape(-1, 4).astype(np.float32) * 3 + 1
    lengths = np.linalg.norm(candidates[:, 2:] - candidates[:, :2], axis=1)
    for index in np.argsort(-lengths)[:8]:
        length = lengths[index]
        if length < 400:
            break
        a, b = candidates[index].reshape(2, 2)
        direction = (b - a) / length
        offsets = points - a
        along = offsets @ direction
        across = offsets[:, 0] * direction[1] - offsets[:, 1] * direction[0]
        in_span = (along >= -24) & (along <= length + 24)
        keep = (np.abs(across) <= 5) & in_span
        # 宽色带上也能找到直线，要求周边的红像素主要集中在窄带内。
        nearby = (np.abs(across) <= 24) & in_span
        if np.count_nonzero(keep) < .45 * np.count_nonzero(nearby):
            continue
        # 虚线可被倒计时遮住一段，但两个相距很远的红标不能当作航线。
        bins = np.histogram(along[keep], bins=16, range=(0, float(length)))[0]
        if np.count_nonzero(bins >= 3) < 10:
            continue
        aligned = points[keep]
        vx, vy, cx, cy = cv2.fitLine(aligned, cv2.DIST_L2, 0, .01, .01).ravel()
        t = (aligned[:, 0] - cx) * vx + (aligned[:, 1] - cy) * vy

        def endpoint(d):
            return float(cx + d * vx), float(cy + d * vy)

        return FlightSegment(endpoint(t.min()), endpoint(t.max()))
    return None

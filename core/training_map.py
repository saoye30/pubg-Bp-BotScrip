"""训练岛专用地图：识别训练地图后，在建筑区域右键标点。"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from core.display import map_to_virtual, map_view
from core.map_vision import player_candidates
from core.landing_map import House, LandingMap, yellow_count

# 训练岛参考图上的区域入口，与第二阶段逐栋搜索的屋顶分开。
APPROACHES = {
    '城镇房区': ((675, 641), (637, 626)),
    '训练仓库': ((685, 694), (812, 733)),
    '码头': ((549, 387),),
    '加油站': ((908, 317),),
    '赛车场': ((384, 490),),
}

BUILDINGS = {
    '城镇房区': ((631, 611), (635, 644), (645, 661), (654, 631), (665, 654),
                 (704, 598), (714, 610), (704, 625)),
    '训练仓库': ((685, 708), (812, 746)),
    '码头': ((525, 413), (553, 400)),
    '加油站': ((920, 308),),
    '赛车场': ((371, 479),),
}


def _island_roofs(image):
    # 训练岛按专用底图配准；小屋顶的质心还要在回退后复现，不能换成正式图的内切点。
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (13, 24, 142), (37, 148, 255))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    return [tuple(map(round, center)) for (_, _, w, h, area), center in zip(stats[1:], centers[1:])
            if 2 <= min(w, h) and max(w, h) <= 40 and max(w, h) <= 4 * min(w, h)
            and area >= 5 and area >= .48 * w * h]


@dataclass(frozen=True)
class IslandView:
    transform: np.ndarray
    player: tuple[float, float] | None
    ambiguous: bool = False

    def project(self, world):
        return tuple(map(float, self.transform @ np.array([*world, 1.])))

    def select(self, area, excluded=(), *, min_distance=24, locations=BUILDINGS):
        if self.player is None or area == '不自动标点':
            return None
        groups = locations if area == '就近房屋' else {area: locations.get(area, ())}
        options = []
        for name, buildings in groups.items():
            for x, y in buildings:
                if (x, y) in excluded:
                    continue
                mx, my = self.project((x, y))
                distance = math.dist(self.player, (mx, my))
                if 22 <= mx < 1058 and 22 <= my < 1058 and distance >= min_distance:
                    options.append((distance, name, (x, y)))
        return min(options)[1:] if options else None

    def action(self, info, area):
        selected = self.select(area)
        if selected:
            name, world = selected
            mx, my = self.project(world)
            return f'{name} {world}', map_to_virtual(info, 420. + mx, my)


class TrainingMapVision:
    """用参考地图的纹理估计裁剪/缩放，避免把训练岛当成正式地图。"""
    def __init__(self, load):
        reference = load('training_map_reference.png')
        self.sift = cv2.SIFT_create(nfeatures=800)
        self.features = self._features(reference) if reference is not None else None

    def _features(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA)
        keys, descriptors = self.sift.detectAndCompute(small, None)
        if descriptors is None or len(keys) < 12:
            return None
        return np.float32([k.pt for k in keys]) / .6, descriptors

    def locate(self, frame, info):
        if self.features is None or frame is None or not info or frame.shape[:2] != (1080, 1920):
            return None
        island = map_view(frame, info)[:, 420:1500]
        current = self._features(island)
        if current is None:
            return None
        ref_pts, ref_desc = self.features
        pts, desc = current
        matches = cv2.BFMatcher().knnMatch(ref_desc, desc, k=2)
        good = [a for a, b in matches if a.distance < .72 * b.distance]
        if len(good) < 12:
            return None
        source = ref_pts[[m.queryIdx for m in good]]
        dest = pts[[m.trainIdx for m in good]]
        matrix, inliers = cv2.estimateAffine2D(source, dest, ransacReprojThreshold=4)
        if matrix is None or int(inliers.sum()) < max(12, int(.55 * len(good))):
            return None
        inside = dest[inliers.ravel() != 0]
        # 允许非等比显示，但不接受翻转、斜切或仅匹配一个小图标的结果。
        sx, sy = matrix[0, 0], matrix[1, 1]
        if (min(np.ptp(inside, axis=0)) < 140 or not .55 <= sx <= 4 or not .85 <= sy / sx <= 1.15
                or max(abs(matrix[1, 0]), abs(matrix[0, 1])) > .025):
            return None
        players = player_candidates(island)
        return IslandView(matrix, players[0] if len(players) == 1 else None, len(players) > 1)


class TrainingMap(LandingMap):
    """训练岛使用独立参考图和区域；共用滚轮、点击复核与新黄标验证。"""
    def _offset(self, info):
        # 训练岛参考图按完整 1080 方形配准，不沿用正式地图的 1050 裁剪。
        return 420, 0

    def _image(self, frame, info):
        self.view = self.bot.training_map_vision.locate(frame, info)
        if self.view is None:
            return None
        return map_view(frame, info)[:, 420:1500]

    def remark(self, info, area, route):
        if not self._ready():
            return None
        self.bot._ground_press('delete')
        center = (540, 540)
        if not self._wheel(info, center, -12):
            return None
        base, current = self._sample(.35)
        if base is None or current != info:
            return None
        if self.view.ambiguous:
            print('训练岛：存在多个玩家候选，不猜测位置。')
            return None
        if self.view.player is None:
            # 指定区域的入口由参考图决定，不依赖玩家位置。就近选区和精标仍须定位玩家。
            if not route.coarse or route.waypoint is not None or area not in APPROACHES:
                print('训练岛：未定位玩家，不能判断最近区域或到达距离。')
                return None
            selected = area, APPROACHES[area][0]
            print(f'训练岛：玩家图标暂不可见，按已配准的「{area}」入口初标。')
        elif route.coarse and route.waypoint is not None:
            distance = math.dist(self.view.player, self.view.project(route.waypoint))
            if distance <= 40 * self.view.transform[0, 0]:
                route.begin_detail()
            else:
                selected = route.area, route.waypoint
        elif route.coarse:
            selected = self.view.select(area, locations=APPROACHES)
            if not selected:
                # 玩家恰在入口上时选同区其他可见的建筑，避免图钉与人物重叠。
                selected = self.view.select(area)
        if not route.coarse:
            selected = self.view.select(route.area or area, route.excluded, min_distance=10)
        if not selected:
            print('训练岛：区域内没有剩余可标记的建筑。')
            return None
        name, world = selected
        anchor = self.view.project(world)
        if not (22 <= anchor[0] < 1058 and 30 <= anchor[1] < 1058):
            return None
        if route.coarse:
            # 首次用全图上的区域入口引路，不依赖局部纹理、屋顶检测或缩放成功。
            target = House(tuple(map(round, anchor)), world)
            if self.view.player is None and yellow_count(base, target.pixel) >= 25:
                print('训练岛：入口已有黄色图标，无法区分玩家和旧标，取消右键。')
                return None
            if self._mark(base, info, target):
                route.area = name
                print(f'训练岛：已确认区域初标 {name} {world}，接近后再放大找房。')
                return target
            return None
        # 第二次使用刚定位的玩家选建筑；就近房屋也锁定首次选中的区域。
        base_view = self.view
        zoomed = True
        try:
            if not self._wheel(info, anchor, 3):
                return None
            detail, current = self._sample(.4)
            if current != info or not self._ready():
                return None
            if detail is not None:
                x, y = self.view.project(world)
            if (detail is None or self.view.player is None or self.view.transform[0, 0] < 1.1 * base_view.transform[0, 0]
                    or not (32 <= x < 1048 and 32 <= y < 1048)):
                print(f'训练岛：放大后无法定位 {name} {world}，缩回全图复核同一栋楼。')
                detail, current = self._restore_overview(info, center, 3)
                zoomed = False
                if detail is None or current != info or self.view.player is None:
                    print('训练岛：未能重新确认全图和玩家，取消右键。')
                    return None
                x, y = self.view.project(world)
                if math.dist((x, y), anchor) > 5 or math.dist((x, y), self.view.player) < 24:
                    print('训练岛：全图位置变化或目标离玩家过近，取消右键。')
                    return None
            # 放大后查找该区域各栋建筑附近的实拍屋顶；优先选离玩家近的有效屋顶。
            scale = float(self.view.transform[0, 0])
            player = self.view.player
            candidates = []
            pixels = _island_roofs(detail)
            for building in BUILDINGS[name]:
                if building in route.excluded:
                    continue
                projected = self.view.project(building)
                for pt in pixels:
                    if (20 <= pt[0] < 1060 and 30 <= pt[1] < 1060
                            and math.dist(pt, projected) <= 6 * scale and math.dist(pt, player) >= 24):
                        candidates.append((math.dist(pt, player), math.dist(pt, projected), pt, building))
            if candidates:
                _, _, pixel, world = min(candidates)
            elif math.dist(player, (x, y)) >= 24:
                pixel = (round(x), round(y))
            else:
                print('训练岛：目标与玩家图标重叠，未找到可独立标记的屋顶。')
                return None
            target = House(pixel, world)
            if self._mark(detail, info, target):
                print(f'训练岛：已确认房区精标 {name} {world}，地图倍率 {scale:.1f}×。')
                return target
            print('训练岛：未确认新黄标，不跟随旧点。')
            return None
        finally:
            if zoomed and self._ready():
                image, current = self._sample()
                if image is not None and current == info and self._wheel(current, center, -12):
                    self.bot._wait_while_running(.35)

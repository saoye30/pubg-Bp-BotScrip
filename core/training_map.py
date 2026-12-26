"""训练岛专用地图：识别训练地图后，在建筑区域右键标点。"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from core.display import map_to_virtual, map_view
from core.map_vision import player_candidates
from core.training_radar import pin_at_roof
from core.landing_map import House, LandingMap, yellow_count

# 参考图原始像素，不是 1080 画布坐标。每栋只登记一个实心屋顶内点；
# 两阶段及排除表共用这个标识，不能用院子入口、连通域质心或相邻色块代替。
BUILDINGS = {
    '城镇房区': ((666, 651), (647, 661), (628, 610), (635, 639), (655, 643),
                 (704, 598), (712, 612), (704, 625)),
    '训练仓库': ((685, 706), (812, 746)),
    '码头': ((523, 418), (551, 404)),
    '加油站': ((920, 308),),
    '赛车场': ((371, 479),),
}


def scene_pin_x(frame):
    """归一化地面画面里的空心黄图钉；避开罗盘、物品栏和小地图。"""
    h, w = frame.shape[:2]
    roi = frame[h//5:2*h//3, w//10:9*w//10]
    mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (24, 145, 145), (35, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = None
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if not (7 <= width <= 17 and 10 <= height <= 23 and .55 <= width/height <= .9):
            continue
        pin = mask[y:y+height, x:x+width]
        # 上半部中心镂空、左右有环，底部收成尖角；排除黄色准星和实心亮斑。
        ring = pin[height//4:height//2]
        third = width//3
        if (ring[:, third:-third].any() or not ring[:, :third].any() or not ring[:, -third:].any()
                or not pin[-2:, third:-third].any() or pin[-2:, :third].any() or pin[-2:, -third:].any()):
            continue
        if found is not None:
            return None
        found = w//10 + x + width//2
    return found


def _on_roof(image, pixel, scales):
    """只核验指定内点所在的屋顶，不从附近寻找替代点。"""
    x, y = pixel
    sx, sy = scales
    radius = math.ceil(42 * max(sx, sy))
    left, top = max(0, x-radius), max(0, y-radius)
    hsv = cv2.cvtColor(image[top:y+radius+1, left:x+radius+1], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (13, 24, 142), (37, 125, 255))
    px, py = x-left, y-top
    # 高饱和图钉、白色图标、细线和小道具都不能提供落点证据。
    if not mask[py, px] or hsv[py, px, 2] < 170 or yellow_count(image, pixel) >= 25:
        return False
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    _, _, w, h, area = stats[labels[py, px]]
    if not (4 <= w/sx <= 40 and 4 <= h/sy <= 40 and area >= max(24*sx*sy, .35*w*h)):
        return False
    depth = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    return depth[py, px] >= max(2., 1.5 * min(sx, sy))


@dataclass(frozen=True)
class IslandView:
    transform: np.ndarray
    player: tuple[float, float] | None
    ambiguous: bool = False

    def project(self, world):
        return tuple(map(float, self.transform @ np.array([*world, 1.])))

    def player_world(self):
        return np.linalg.solve(self.transform[:, :2], self.player - self.transform[:, 2])

    def select(self, area, excluded=(), *, min_distance=24, locations=BUILDINGS):
        if self.player is None or area == '不自动标点':
            return None
        groups = locations if area == '就近房屋' else {area: locations.get(area, ())}
        player = self.player_world()
        options = []
        for name, buildings in groups.items():
            for x, y in buildings:
                if (x, y) in excluded:
                    continue
                mx, my = self.project((x, y))
                if (22 <= mx < 1058 and 30 <= my < 1058
                        and math.dist(self.player, (mx, my)) >= min_distance):
                    options.append((math.dist(player, (x, y)), name, (x, y)))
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
        self.detail_features = self._features(reference, 1.) if self.features is not None else None

    def _features(self, image, scale=.6):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        keys, descriptors = self.sift.detectAndCompute(small, None)
        if descriptors is None or len(keys) < 12:
            return None
        return np.float32([k.pt for k in keys]) / scale, descriptors

    def locate(self, frame, info):
        if self.features is None or frame is None or not info or frame.shape[:2] != (1080, 1920):
            return None
        island = map_view(frame, info)[:, 420:1500]
        matrix = self._register(self.features, self._features(island))
        if matrix is None and self.detail_features is not None:
            # 高倍率图只覆盖参考图的一小块，用原尺寸参考纹理反查缩小后的局部图。
            matrix = self._register(self.detail_features, self._features(island, .4), detail=True)
        if matrix is None:
            return None
        players = player_candidates(island)
        return IslandView(matrix, players[0] if len(players) == 1 else None, len(players) > 1)

    @staticmethod
    def _register(reference, current, *, detail=False):
        if current is None:
            return None
        (src, first), (dst, second) = (current, reference) if detail else (reference, current)
        matches = cv2.BFMatcher().knnMatch(first, second, k=2)
        good = [a for a, b in matches if a.distance < .72 * b.distance]
        if len(good) < 12:
            return None
        source = src[[m.queryIdx for m in good]]
        dest = dst[[m.trainIdx for m in good]]
        if detail:
            source, dest = dest, source
        matrix, inliers = cv2.estimateAffine2D(source, dest, ransacReprojThreshold=4)
        if matrix is None or int(inliers.sum()) < max(12, int(.55 * len(good))):
            return None
        inside = dest[inliers.ravel() != 0]
        # 允许非等比显示，但不接受翻转、斜切或仅匹配一个小图标的结果。
        sx, sy = matrix[0, 0], matrix[1, 1]
        scale_ok = 3 <= sx <= 9 if detail else .55 <= sx <= 4
        if (min(np.ptp(inside, axis=0)) < 140 or not scale_ok or not .85 <= sy / sx <= 1.15
                or max(abs(matrix[1, 0]), abs(matrix[0, 1])) > (.008 * sx if detail else .025)):
            return None
        return matrix


class TrainingMap(LandingMap):
    """训练岛使用独立参考图和区域；共用滚轮、点击复核与新黄标验证。"""
    _min_detail_scale = None
    _click_target = None

    def _offset(self, info):
        # 训练岛参考图按完整 1080 方形配准，不沿用正式地图的 1050 裁剪。
        return 420, 0

    def _image(self, frame, info):
        self.view = self.bot.training_map_vision.locate(frame, info)
        if self.view is None:
            return None
        # _mark 移动光标后还会取新帧复核；不能仅凭屋顶周围纹理相似就放行。
        if self._min_detail_scale is not None:
            if (self.view.ambiguous or self.view.player is None
                    or not np.all(self.view.transform.diagonal() >= self._min_detail_scale)):
                return None
        if self._click_target is not None:
            # 仅复核移动光标后的首帧。点击后的新黄标本身也可能像玩家圆点。
            target, self._click_target = self._click_target, None
            if (self.view.ambiguous or math.dist(self.view.project(target.world), target.pixel) > 1.5
                    or (self.view.player is not None and math.dist(self.view.player, target.pixel) < 24)):
                return None
        return map_view(frame, info)[:, 420:1500]

    def _mark(self, image, info, target):
        if not _on_roof(image, target.pixel, self.view.transform.diagonal()):
            print(f'训练岛：无法确认 {target.world} 的屋顶内点，取消标点。')
            return False
        self._click_target = target
        try:
            return super()._mark(image, info, target)
        finally:
            self._click_target = None

    def _verify_original_pin(self, base, info, target):
        # 两帧均须配准同一栋楼，且空心图钉尖端就在原屋顶。
        anchor, world = target.pixel, target.world
        if not pin_at_roof(base, anchor, self.bot.radar_templates):
            print('训练岛：原屋顶附近有未确认的黄色图标，不复用。')
            return None
        fresh, current = self._sample(.16)
        if (fresh is None or current != info or self.view.player is None or self.view.ambiguous
                or math.dist(self.view.project(world), anchor) > 1.5
                or math.dist(self.view.player_world(), world) <= 40
                or not pin_at_roof(fresh, anchor, self.bot.radar_templates)):
            print('训练岛：第二帧未确认原屋顶黄标，停步复核。')
            return None
        print(f'训练岛：确认原黄标仍在屋顶 {world}，继续跟随。')
        return target

    def _select(self, route, area):
        name = route.area or area
        world = route.waypoint
        if self.view.player is None:
            # 只有指定房区、尚无初标时才可不依赖玩家位置。
            if route.coarse and world is None and name in BUILDINGS:
                return name, BUILDINGS[name][0]
            return None
        if world is not None and world not in route.excluded:
            # 关图后由 HouseRoute.marked 写入 waypoint；精标成功才加入 excluded。
            # 无论丢标复核、已到达还是精标失败重试，都不能重选另一栋。
            if world not in BUILDINGS.get(name, ()):
                return None
            if route.coarse and math.dist(self.view.player_world(), world) <= 40:
                route.begin_detail()
            return name, world
        selected = self.view.select(name, route.excluded, min_distance=24 if route.coarse else 10)
        if route.coarse and not selected:
            # 已在屋顶附近，直接放大，避免在全图上覆盖玩家图标。
            selected = self.view.select(name, route.excluded, min_distance=10)
            if selected:
                route.area, route.waypoint = selected
                route.begin_detail()
        return selected

    def remark(self, info, area, route):
        if area == '不自动标点' or not self._ready():
            return None
        # 先保留已验证的初标。否则图钉若尚未消失，会挡住待核验的屋顶。
        recheck = route.coarse and route.waypoint is not None
        if not recheck and self.bot._ground_press('delete') is False:
            return None
        center = (540, 540)
        if not self._wheel(info, center, -12):
            return None
        base, current = self._sample(.35)
        if base is None or current != info:
            return None
        if self.view.ambiguous:
            print('训练岛：存在多个玩家候选，不猜测位置。')
            return None
        selected = self._select(route, area)
        if not selected:
            print('训练岛：无法定位玩家或没有可标记的建筑。')
            return None
        name, world = selected
        anchor = tuple(map(round, self.view.project(world)))
        if not (22 <= anchor[0] < 1058 and 30 <= anchor[1] < 1058):
            return None
        if route.coarse:
            target = House(anchor, world)
            if recheck and yellow_count(base, anchor) >= 25:
                return self._verify_original_pin(base, info, target)
            if not recheck or _on_roof(base, anchor, self.view.transform.diagonal()):
                if not self._mark(base, info, target):
                    return None
                route.area = name
                print(f'训练岛：已确认屋顶初标 {name} {world}，接近后再放大精标。')
                return target
            # 仅限已确认过的同一栋楼。用放大图复核屋顶，不把远距离复核当成抵达。
            print(f'训练岛：全图无法确认原屋顶 {world}，放大复核初标。')
        elif recheck:
            # 本次全图复核才发现已经接近，需要清除原标再放大精标。
            if self.bot._ground_press('delete') is False:
                return None
        # 全图只提供放大锚点。失败时由调用端统一关图和计次。
        base_scale = self.view.transform.diagonal()
        steps = 3
        if not self._wheel(info, anchor, steps):
            return None
        self._min_detail_scale = 1.1 * base_scale
        try:
            detail, current = self._sample(.4)
            if current != info or not self._ready():
                return None
            if detail is None:
                print('训练岛：未确认地图放大或唯一玩家，取消放大标点。')
                return None
            # 放大可能同时平移和非等比缩放，重新配准同一参考点，绝不按玩家重排。
            pixel = tuple(map(round, self.view.project(world)))
            if not (all(32 <= v < 1048 for v in pixel) and math.dist(pixel, self.view.player) >= 24):
                print('训练岛：原屋顶越界或与玩家图标重叠，取消放大标点。')
                return None
            scale = float(self.view.transform[0, 0])
            target = House(pixel, world)
            # Delete 未清掉初标时，图钉会挡住屋顶。只认本路线已确认过的同一栋，
            # 两种倍率分别按当前配准位置验尖端，不对着原标再右键。
            reuse = not route.coarse and route.coarse_mark == world and yellow_count(detail, pixel) >= 25
            if reuse:
                templates = self.bot.radar_templates
                if (not pin_at_roof(base, anchor, templates)
                        or not pin_at_roof(detail, pixel, templates, scale=scale)):
                    print('训练岛：全图与放大图未确认同一屋顶黄标，停步复核。')
                    return None
            elif not self._mark(detail, info, target):
                print('训练岛：未确认新黄标，不跟随旧点。')
                return None
        finally:
            self._min_detail_scale = None
            # 恢复帧仅供确认地图，绝不再用于右键。失焦或窗口变化时不追加输入。
            overview = None
            if (current is None or current == info) and self._ready():
                overview, current = self._restore_overview(info, center, steps)
        if (overview is None or current != info
                or not np.allclose(self.view.transform.diagonal(), base_scale, rtol=.05)):
            print('训练岛：放大标点后无法确认地图恢复，不跟随标点。')
            return None
        if reuse:
            restored = tuple(map(round, self.view.project(world)))
            if (self.view.player is None or self.view.ambiguous
                    or not (22 <= restored[0] < 1058 and 30 <= restored[1] < 1058)
                    or not pin_at_roof(overview, restored, templates)):
                print('训练岛：恢复全图后未确认原屋顶黄标，停步复核。')
                return None
            print(f'训练岛：已核实原屋顶黄标 {name} {world}，复用为精标。')
            return target
        stage = '屋顶初标' if route.coarse else '房区精标'
        print(f'训练岛：已确认{stage} {name} {world}，地图倍率 {scale:.1f}×。')
        return target

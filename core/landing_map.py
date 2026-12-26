"""落地后重新定位、缩放和标记房区。区域标引路，接近后再选屋顶。"""
from dataclasses import dataclass
import math

import cv2
import numpy as np
import win32api
import win32con
import win32gui

from core.display import map_to_virtual, map_view
from core.ground import damage_flash
from core.map_vision import player_candidates, player_position


@dataclass(frozen=True)
class House:
    pixel: tuple        # 当前视口内实际右键位置
    world: tuple        # 全图坐标，跨缩放记录已选点
    point_id: int | None = None


def _wide_zoom_ratio(base, player, zoomed, current, threshold):
    # 16 倍时，360 像素局部图只对应全图 22.5 像素，几乎全被玩家图标遮住。
    # 改用地图主体；缩放中心是原标而非玩家，按两帧实际玩家位置对齐。
    h, w = zoomed.shape[:2]
    side = min(960, h, w)
    if side < 720:
        return None
    left, top = (w - side) // 2, (h - side) // 2
    terrain = cv2.cvtColor(zoomed[top:top+side, left:left+side], cv2.COLOR_BGR2GRAY)
    terrain = cv2.resize(terrain, (side // 2, side // 2), interpolation=cv2.INTER_AREA)
    overview = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    pins = cv2.inRange(cv2.cvtColor(base, cv2.COLOR_BGR2HSV), (18, 135, 135), (37, 255, 255))
    usable = cv2.bitwise_not(cv2.dilate(pins, np.ones((5, 5), np.uint8)))
    best, ratio = max(.45, threshold), None
    for size in range(max(48, side // 20), side // 7 + 1):
        scale = side / size
        x = round(player[0] - (current[0] - left) / scale)
        y = round(player[1] - (current[1] - top) / scale)
        if x < 4 or y < 4 or x + size + 4 > base.shape[1] or y + size + 4 > base.shape[0]:
            continue
        sample = overview[y-4:y+size+4, x-4:x+size+4]
        reduced = cv2.resize(terrain, (size, size), interpolation=cv2.INTER_AREA)
        # 排除全图中大小不随缩放改变的玩家图标和重叠黄标，只比较外围地形。
        mask = usable[y:y+size, x:x+size].copy()
        cv2.circle(mask, (round(player[0]-x), round(player[1]-y)), 17, 0, -1)
        if cv2.countNonZero(mask) < size * size / 2 or cv2.meanStdDev(reduced, mask=mask)[1][0, 0] < 5:
            continue
        scores = cv2.matchTemplate(sample, reduced, cv2.TM_CCOEFF_NORMED, mask=mask)
        score = scores.max()
        if np.isfinite(score) and score > best:
            best, ratio = score, scale
    return ratio


def zoom_ratio(base, player, zoomed, current):
    """在玩家附近匹配地形；不假定每个滚轮刻度固定放大多少。"""
    def patch(image, center, side):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.getRectSubPix(gray, (side, side), tuple(map(float, center)))

    detail = patch(zoomed, current, 360)
    overview = patch(base, player, 360)
    # 玩家图标本身不会跟着地图放大，屏蔽它，避免用图标估算倍率。
    cv2.circle(detail, (180, 180), 17, int(detail.mean()), -1)
    cv2.circle(overview, (180, 180), 17, int(overview.mean()), -1)
    # 未响应滚轮时，相似地形也可能匹配到最小放大倍率。用原比例作对照。
    unchanged = cv2.matchTemplate(overview, detail[5:-5, 5:-5], cv2.TM_CCOEFF_NORMED).max()
    best = (max(.36, unchanged), None)
    for side in range(44, 321, 4):
        reduced = cv2.resize(detail, (side, side), interpolation=cv2.INTER_AREA)
        i = (360 - side) // 2
        sample = overview[i-5:360-i+5, i-5:360-i+5]
        if reduced.std() < 5 or sample.std() < 5:
            continue
        score = cv2.matchTemplate(sample, reduced, cv2.TM_CCOEFF_NORMED).max()
        if score > best[0]:
            best = (score, 360 / side)
    if best[0] < .65:
        wide = _wide_zoom_ratio(base, player, zoomed, current, best[0])
        if wide is not None:
            return wide
    return best[1]


def _roof_candidates(image, scale):
    # 低饱和的奶白屋顶与偏黄屋顶。屋顶必须有实心内部，细路、字形、图钉不能成为落点。
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (12, 16, 150), (37, 148, 255))
    # 蓝圈把浅黄屋顶染成淡蓝。仅在周围确有大片深蓝地形时采纳，不把蓝色图标当屋顶。
    blue = cv2.inRange(hsv, (108, 20, 185), (121, 82, 255))
    terrain = cv2.inRange(hsv, (105, 95, 55), (125, 255, 200))
    side = max(51, 2 * round(4 * scale) + 1)
    blue[cv2.blur(terrain, (side, side)) < 100] = 0
    mask |= blue
    pins = cv2.inRange(hsv, (18, 150, 145), (37, 255, 255))
    mask[cv2.dilate(pins, np.ones((5, 5), np.uint8)) != 0] = 0
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    # 大倍率下仓库长边能超过 62 像素，同时排除被放大的碎亮斑和细线。
    min_side = max(3, scale)
    max_side = max(62, 8 * scale)
    result = []
    for i, ((x, y, w, h, area), center) in enumerate(zip(stats[1:], centers[1:]), 1):
        if not (min_side <= min(w, h) and max(w, h) <= max_side and max(w, h) <= 4 * min(w, h)
                and area >= max(9, 1.5 * scale ** 2, .45 * w * h)):
            continue
        patch = (labels[y:y+h, x:x+w] == i).astype(np.uint8)
        depth = cv2.distanceTransform(np.pad(patch, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        min_depth = max(min_side / 2, 3 if area > 60 else 2)
        peak = depth.max()
        if peak < min_depth:
            continue
        cx, cy = map(round, center)
        if depth[cy-y, cx-x] < min_depth:  # L 形楼的质心可能在楼外。
            dx, dy = cv2.minMaxLoc(depth)[3]
            cx, cy = int(x + dx), int(y + dy)
        # 确实够大、内部厚实且贴合旋转矩形的独栋无需邻楼佐证。
        strong = False
        if area >= 4 * scale ** 2 and peak >= .8 * scale:
            a, b = cv2.minAreaRect(cv2.findNonZero(patch))[1]
            strong = max(a, b) >= 2.3 * scale and area >= .65 * (a + 1) * (b + 1)
        result.append(((cx, cy), strong))
    return result


def roofs(image, scale=1.):
    return [xy for xy, _ in _roof_candidates(image, scale)]


def choose_house(image, player, origin, scale, points, excluded):
    """以本帧玩家为原点选实际屋顶，不点击一组建筑之间的空地。"""
    if not math.isfinite(scale) or scale <= 1:
        return None

    def eligible(world, strong):
        # 16 倍下全图 8 像素覆盖 128 像素，足以误排整组邻楼。清楚的屋顶按图标间距避让。
        gap = max(2, min(8, 32 / scale)) if strong else 8
        return (max(gap, 32 / scale) <= math.dist(origin, world) <= 105
                and all(math.dist(world, old) >= gap for old in excluded))

    def visible(x, y):
        return 20 <= x < image.shape[1] - 20 and 30 <= y < image.shape[0] - 20

    houses = [(p['x'], p['y'], p['id']) for p in points if p.get('kind') == 'house']
    nearby = [(xy, strong) for xy, strong in _roof_candidates(image, scale)
              if visible(*xy) and math.dist(xy, player) <= 120 * scale]
    choices = []
    for (x, y), strong in nearby:
        world = (origin[0] + (x - player[0]) / scale, origin[1] + (y - player[1]) / scale)
        if not eligible(world, strong):
            continue
        # 只用同图的房区作先验，BP、厕所、经验点都不是房屋证据。
        known = min(((math.dist(world, (hx, hy)), ident) for hx, hy, ident in houses),
                    default=(math.inf, None))
        neighbors = sum(3 <= math.dist((x, y), other) <= 12 * scale for other, _ in nearby)
        if not strong and not neighbors and known[0] > 9:
            continue
        score = math.dist(origin, world) - min(3, neighbors) * 1.5 - (6 if known[0] <= 9 else 0)
        # 优先完整屋顶，但不为此舍近求远，跨过整片已经确认的房区。
        if strong:
            score -= 8
        choices.append((score, House((x, y), world, known[1] if known[0] <= 9 else None)))
    if choices:
        return min(choices, key=lambda c: c[0])[1]


def yellow_count(image, pixel):
    x, y = pixel
    hsv = cv2.cvtColor(image[max(0, y-28):y+10, max(0, x-14):x+15], cv2.COLOR_BGR2HSV)
    return cv2.countNonZero(cv2.inRange(hsv, (18, 145, 145), (37, 255, 255)))


class _DamageOnMap(Exception):
    """结束本轮同步缩放、点击复核或还原；由 remark 统一核验关图。"""


class LandingMap:
    def __init__(self, bot, *, watch_damage=False):
        self.bot = bot
        self.watch_damage = watch_damage
        self.interrupted = False

    def _ready(self):
        return self.bot._ground_input_allowed() and not self.bot.check_interrupt()

    def _sample(self, delay=0):
        if not self._ready() or not self.bot._wait_while_running(delay) or not self._ready():
            return None, None
        frame, info = self.bot.capture_game_screen()
        if frame is None or not info:
            return None, None
        return self._image(frame, info), info

    def _offset(self, info):
        return info['map_offset']

    def _image(self, frame, info):
        if not self.bot.find_image(frame, 'naozhong')[0]:
            return None
        if self.watch_damage and damage_flash(frame):
            self.interrupted = True
            raise _DamageOnMap
        x, y = self._offset(info)
        size = self.bot.MAP_SIZE
        return map_view(frame, info)[y:y+size, x:x+size]

    def _wheel(self, info, anchor, steps):
        if not self._ready():
            return False
        mx, my = self._offset(info)
        ox, oy = info['map_offset']
        point = self.bot.convert_to_screen((anchor[0]+mx-ox, anchor[1]+my-oy), info)
        win32api.SetCursorPos(point)
        # 游戏先处理指针移动，再读取滚轮；偏离目标时不能继续绕错误位置缩放。
        if not self.bot._wait_while_running(.08):
            return False
        for i in range(abs(steps)):
            if not self._ready():
                return False
            if i and i % 4 == 0:
                image, current = self._sample()
                if current != info:
                    return False
                if image is None:
                    if steps > 0:
                        print(f'房区标点：放大第 {i} 格后丢失地图识别，停止继续放大。')
                        self._partial_zoom = i
                    return False
            offset = math.dist(win32gui.GetCursorPos(), point)
            if offset > 2:
                print(f'房区标点：光标偏离预定位置 {offset:.1f} 像素，取消缩放。')
                return False
            win32api.mouse_event(win32con.MOUSEEVENTF_WHEEL, 0, 0, 120 if steps > 0 else -120, 0)
            if not self.bot._wait_while_running(.045):
                return False
        return True

    def _restore_overview(self, info, center, steps):
        """只撤销刚发出的缩放；重新确认地图前不允许标点或关图。"""
        if not self._ready():
            return None, None
        frame, current = self.bot.capture_game_screen()
        if frame is None or current != info or not self._ready():
            return None, None
        # 未识别的局部图也可能是用户已关图；不在地面滚轮切换武器。
        if self._image(frame, current) is None:
            from logic.solo import cursor_visible
            if not cursor_visible():
                print('房区标点：地图与光标均不可见，停止缩放。')
                return None, None
        # 每批不超过三格，允许在放大图纹理不足时退回已核验的全图。
        while steps > 0:
            count = min(3, steps)
            if not self._wheel(info, center, -count):
                return None, None
            steps -= count
        return self._sample(.4)

    def _mark(self, image, info, target):
        x, y = target.pixel
        mx, my = self._offset(info)
        action = ('房区', map_to_virtual(info, x+mx, y+my))
        before = yellow_count(image, target.pixel)

        def verify(frame, current):
            fresh = self._image(frame, current)
            if fresh is None:
                print('房区标点：移动光标后未能复核地图或目标。')
                return None
            # 游戏内十字线和指针会覆盖目标本身。用外围地形复核，仍拒绝拖动后的旧坐标。
            roi = np.s_[max(0, y-48):y+49, max(0, x-48):x+49]
            diff = cv2.absdiff(image[roi], fresh[roi])
            yy, xx = np.ogrid[:diff.shape[0], :diff.shape[1]]
            outer = (abs(xx - min(48, x)) > 4) & (abs(yy - min(48, y)) > 4)
            outer &= (abs(xx - min(48, x)) > 20) | (abs(yy - min(48, y)) > 20)
            change = diff[outer].mean()
            if change < 8:
                return action
            print(f'房区标点：目标周围地形变化过大（差值 {change:.1f}），取消旧坐标。')

        if not self._ready() or not self.bot._click_verified_action(action, info, verify, button='right', direct=True):
            print(f'房区标点：本次未发送右键，目标 {target.pixel}。')
            return False
        print(f'房区标点：已发送右键，目标 {target.pixel}，等待新黄标。')
        for _ in range(3):
            marked, current = self._sample(.16)
            if marked is None or current != info:
                break
            if yellow_count(marked, target.pixel) >= before + 25:
                return True
        print('房区标点：右键后未确认新增黄标，不追旧点。')
        return False

    def mark_jump(self, info, coords):
        """只在本局地图和目标附近确认新增黄标后才交给跳伞导航。"""
        image, current = self._sample()
        if image is None or current != info:
            return False
        x, y = coords
        if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
            return False
        return self._mark(image, info, House(coords, coords))

    def _restore(self, center, zoomed):
        current, info = self._sample()
        if current is None:
            return
        if zoomed:
            self._wheel(info, center, -12)
            current, info = self._sample(.35)
        if current is not None:
            self.bot._ground_press('m')
            self.bot._wait_while_running(.35)

    def remark(self, route):
        route.overview_failed = False  # 开图、输入等失败不能沿用上一轮的定位结果。
        self.interrupted = False
        self._opened = False
        try:
            return self._remark(route)
        except _DamageOnMap:
            if self._opened:
                # 只关自己打开且仍看得见的地图，不为恢复倍率继续滚轮。
                self.watch_damage = False
                try:
                    self._restore(None, False)
                finally:
                    self.watch_damage = True
            return None

    def _remark(self, route):
        bot = self.bot
        image, info = self._sample()
        if info is None or not self._ready():
            return None
        if self.watch_damage and image is not None:
            return None  # 用户手动打开的地图不接管。
        if image is None:
            if bot._ground_press('m') is False:
                return None
            self._opened = True
            for _ in range(6):
                image, info = self._sample(.25)
                if image is not None:
                    break
            else:
                print('落地：未确认大地图，跳过缩放和点击。')
                return None
        center = (bot.MAP_SIZE // 2,) * 2
        zoomed = False
        try:
            if not self._wheel(info, center, -12):
                return None
            base, current = self._sample(.35)
            if base is None or current != info or not self._ready():
                return None
            players = player_candidates(base)
            route.overview_failed = len(players) != 1
            if route.overview_failed:
                reason = '未找到自身图标' if not players else '有多个相似图案，未确认自身圆心'
                print(f'落地：全图{reason}，保留原标，不放大、不点击。')
                return None
            origin = players[0]
            # 图钉可能正压在玩家上。只有唯一定位后才能清标，不能把原标坐标当作玩家。
            if bot._ground_press('delete') is False:
                return None
            if route.coarse:
                # 丢标不等于到达。全图确认仍在远处时只恢复原跳伞区域标。
                if math.dist(origin, route.waypoint) > 24:
                    # 清标前的全图不能用作新增黄标的计数基线。
                    if yellow_count(base, route.waypoint) >= 25:
                        base, current = self._sample(.16)
                        fresh = player_position(base) if base is not None and current == info else None
                        if fresh is None or math.dist(fresh, origin) > 3:
                            return None
                    target = House(route.waypoint, route.waypoint)
                    return target if self._mark(base, info, target) else None
                route.begin_detail()
            steps = route.detail_steps
            anchor = route.waypoint if route.waypoint is not None else origin
            print(f'落地：已定位玩家 {tuple(map(round, origin))}，在标点 {tuple(map(round, anchor))} 放大 {steps} 格搜索房区。')
            zoomed = True
            self._partial_zoom = 0
            if self._wheel(info, anchor, steps):
                detail, current = self._sample(.4)
                if current != info:
                    return None
            elif self._partial_zoom:
                detail = None
            else:
                return None
            if detail is None:
                route.detail_failed('未识别到放大地图')
                self._restore_overview(info, center, self._partial_zoom or steps)
                zoomed = False
                return None
            player = player_position(detail)
            if player is None:
                route.detail_failed('放大图未确认唯一玩家')
                return None
            scale = zoom_ratio(base, origin, detail, player)
            if scale is None:
                route.detail_failed('全图与放大图地形不匹配，未确认倍率')
                return None
            target = choose_house(detail, player, origin, scale, bot.target_points, route.excluded)
            if target is None:
                route.detail_failed(f'已识别倍率 {scale:.1f}×，未确认可用屋顶')
                return None
            if not self._mark(detail, info, target):
                return None
            print(f'落地：房区已重标 {tuple(map(round, target.world))}，识别倍率 {scale:.1f}×。')
            return target
        finally:
            if not self.interrupted:
                self._restore(center, zoomed)


def dim_compass_pin(frame):
    """归一化 HUD 中偏暗的罗盘图钉。只复核准星附近、下端收窄的唯一黄色尖角。"""
    h, w = frame.shape[:2]
    if (w, h) != (1920, 1080):
        return None
    roi = frame[31:41, 740:1180]
    mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (18, 75, 125), (40, 255, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    found = None
    for x, y, bw, bh, area in stats[1:]:
        if not (7 <= bw <= 15 and 5 <= bh <= 9 and 6 <= y+bh <= 9 and 22 <= area <= 72):
            continue
        tip = mask[y:y+bh, x:x+bw] != 0
        if (tip.sum(axis=1).max() < 7 or tip[-2:].mean() > .67
                or tip[-2:, bw//3:bw-bw//3].mean() < .6):
            continue
        if found is not None:
            return None
        found = int(740+x+bw//2)
    return found


def near_roof_pin(frame, compass_x):
    """只在已到楼前时用近处空心场景标佐证罗盘方向，不据此推算距离或绕楼角度。"""
    h, w = frame.shape[:2]
    if compass_x is None or abs(compass_x - w/2) > .18*w:
        return False
    # 靠近屋顶时图钉会落到视野下部，比远处的图钉更大。排除右下小地图。
    roi = frame[h//2:5*h//6, w//10:3*w//4]
    mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (21, 95, 140), (36, 255, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    matches = 0
    for x, y, bw, bh, area in stats[1:]:
        if not (14 <= bw <= 21 and 18 <= bh <= 26 and .60 <= bw/bh <= .92 and .20 < area/(bw*bh) < .72):
            continue
        dx = x + bw/2 + w//10 - w/2
        if dx * (compass_x-w/2) < 0 and abs(dx) > .06*w:
            continue
        pin = mask[y:y+bh, x:x+bw]
        ring = pin[bh//4:bh//2]
        third = bw//3
        if (ring[:, :third].any() and ring[:, -third:].any() and not ring[:, third:-third].any()
                and pin[-2:, third:-third].any() and not pin[-2:, :third].any() and not pin[-2:, -third:].any()):
            matches += 1
    return matches == 1


class EntranceSearch:
    """先在能看清立面的距离绕楼；只有一层门候选才允许离开观察圈直走。"""
    def __init__(self, now):
        self.deadline = now + 20
        self.last_near = now
        self.circling = False
        self.back_since = None
        self.bearing = None
        self.turn = self.best_turn = 0.
        self.limit = now + 96
        self.last_step = now
        self.approaching = self.rejected = False
        self.door_seen = self.door_progress = now
        self.door_height = 0.
        self.door_x = None

    def lap_complete(self, offset):
        # 小地图北向固定；向右横移并看向楼心时，屋顶相对玩家逆时针旋转。
        # 累计净转角而非绝对值，贴着同一面墙反复摆动不算绕完。
        if offset is None or not 3 <= math.hypot(*offset) <= 24:
            return False
        angle = math.atan2(offset[1], offset[0])
        if self.bearing is not None:
            delta = math.remainder(self.bearing - angle, math.tau)
            if abs(delta) > math.pi / 2:
                self.bearing = None
                return False
            self.turn += delta
        self.bearing = angle
        return self.turn >= math.radians(340)

    def step(self, now, width, height, pin, wall, door, offset, *, near_pin=False, strafing=False):
        """返回水平偏差、纵向按键和是否向右绕行。F 提示在调用前独立核验。"""
        # 只在连续画面中补回没有横移的时间，不能让暂停或失焦形成无限续期。
        elapsed, self.last_step = now - self.last_step, now
        center = width / 2
        distance = math.hypot(*offset) if offset is not None else math.inf
        if offset is not None:
            self.last_near = now if distance <= 24 else -math.inf
        near = now - self.last_near <= 3.5 or (offset is None and near_pin)

        if (self.circling and not strafing and 0 < elapsed <= .5
                and (door or wall or (pin is not None and near))):
            self.deadline = min(self.limit, self.deadline + elapsed)

        # 不以 F 作为靠近的前提。门框持续变大说明还在接近，不能按固定秒数打断。
        if door is not None:
            self.door_seen = now
            # 两个入口可能无缝交替出现在画面中，不能一直排除上一处以外的门。
            if self.door_x is not None and abs(door['x'] - self.door_x) > max(.13 * width, door['w']):
                self.approaching = self.rejected = False
            self.door_x = door['x']
            if not self.rejected:
                self.back_since = None
                error = door['x'] - center
                if not self.approaching or door['h'] > self.door_height * 1.08:
                    self.door_height, self.door_progress = door['h'], now
                    self.deadline = min(self.limit, max(self.deadline, now + 4))
                self.approaching = True
                if now - self.door_progress < 2.5:
                    if 'stairs' in door:
                        # 先走到踏步正面；靠近门槛后只以门心为准。
                        weight = max(0., min(.65, 1.4 - 2*door['h']/height))
                        error += weight * (door['stairs'] - door['x'])
                    aligned = abs(error) <= max(35, min(90, door['w'] * .4))
                    return error, 'w' if aligned else None, False
                self.approaching, self.rejected = False, True
                print('导航：门框未再接近且没有推门提示，拉开距离继续看一层。')
        elif now - self.door_seen >= .5:
            self.approaching = self.rejected = False
        elif self.approaching:
            return None, None, False  # 短暂丢框时停步等新画面，不凭旧坐标向前走。

        # 屋顶标不一定在建筑正中。优先看立面占屏高度，丢框时才用小地图半径。
        if pin is not None and near:
            error = pin - center
        elif wall:
            error = wall['x'] - center
        elif door and self.rejected:
            error = door['x'] - center
        else:
            return None, None, False
        if not self.circling:
            self.circling = True
            self.deadline = min(self.limit, now + 32)
            print('导航：与房屋保持观察距离，绕楼寻找一层入口。')
        if self.lap_complete(offset):
            self.deadline = now
            print('导航：已绕本栋约一圈，仍未确认入口。')
            return None, None, False
        # 只有净绕行进度创出新高才续期；同一面墙前反复摆动不计。
        if self.turn >= self.best_turn + math.radians(20):
            self.best_turn = self.turn
            self.deadline = min(self.limit, max(self.deadline, now + 32))
        if abs(error) > .18 * width:
            return error, None, False
        backing = self.back_since is not None
        if wall:
            ratio = wall['h'] / height
            close = ratio > (.50 if backing else .62)
            far = ratio < .34
        else:
            close = distance < (10 if backing else 8)
            far = 14 < distance <= 24
        if not close:
            self.back_since = None
        elif abs(error) > 100:
            return error, None, False
        else:
            if not backing:
                self.back_since = now
            # 身后可能也是障碍。退不开先侧移换观察点，不能一直按 S。
            if now - self.back_since < 1.5:
                return error, 's', False
            if now - self.back_since >= 3:
                self.back_since = None
        return error, 'w' if far and abs(error) <= 100 else None, True


class HouseRoute:
    """区域标和精标独立计次；只有已验证的标记才允许导航。"""
    def __init__(self, jump=None, *, coarse=False, recovery_delays=()):
        self.excluded = [] if jump is None else [jump]
        self.search = None
        self.remaining = 3
        self.retry_at = 0.
        self.active = False
        self.coarse = coarse
        self.coarse_radius = 65
        self.detail_steps = 6
        self.retry_jump = False
        self.solo_jump = False
        self.visual_fallback = False
        self.open_walk_seconds = 0.
        self.jump_recheck_delay = 15
        self.overview_failed = False
        self.area = None
        self.waypoint = jump
        self.coarse_mark = None  # 选中的候选屋顶不一定已成功打过初标。
        self.recovery_delays = iter(recovery_delays)
        self.map_misses = 0
        self.has_detail = False

    @classmethod
    def from_jump(cls, jump, now, *, solo=False):
        # 飞行期间已经完成首标。落地才开始地面导航计时。
        route = cls.from_waypoint(jump, now)
        route.coarse_radius = None  # 首次有效测距后确定，训练岛、跑圈和补点不变。
        route.retry_jump = True
        if solo:
            route.solo_jump = True
            route.jump_recheck_delay = 3
        return route

    @classmethod
    def from_waypoint(cls, waypoint, now):
        route = cls(waypoint, coarse=True)
        route._start(now)
        return route

    @property
    def at_house(self):
        return self.search is not None

    @property
    def entry_until(self):
        return self.search.deadline if self.search else None

    def walked_open_lane(self, now, elapsed):
        """只累计连续有效的步行帧；换位后以新位置为中心复核一次，不再追原标。"""
        if self.waypoint is None:
            return False
        self.open_walk_seconds += elapsed
        if self.open_walk_seconds < 3:
            return False
        self.waypoint = None
        self.coarse = False
        self.remaining = 1
        self.retry_at = now + .35
        print('导航：已向空旷处换位，停步重新定位并搜索房区。')
        return True

    def start_visual_search(self, now):
        # 只接受地面新画面复核的建筑。原区域标既不是屋顶，也不能用于绕楼。
        self.solo_jump = False
        self.coarse = False
        self.waypoint = None
        self.search = EntranceSearch(now)
        print('导航：已复核前方建筑，仅按可见门和外墙寻找入口。')

    def finish_house(self, now):
        # 已精标的楼在 marked 中就记入排除表，离屋或找门超时后改选下一栋。
        self.search = None
        if self.visual_fallback:
            # 换位后只有一次重新定位机会，不反复接管同一面墙。
            self.visual_fallback = False
            self.remaining = 1
        self.retry_at = now

    def due(self, now):
        return not self.active and not self.at_house and self.remaining > 0 and now >= self.retry_at

    def begin_detail(self):
        self.coarse = False
        self.remaining = 3
        print('导航：已接近区域标，停步重新开图，放大搜索房区。')

    def detail_failed(self, reason):
        # 每次都从全图重新定位，只有看清地图却无法选屋时才改变缩放档位。
        self.detail_steps = 4 if self.detail_steps > 4 else 3
        retry = f'下次放大 {self.detail_steps} 格。' if self.remaining > 1 else ''
        print(f'落地：{reason}，未标点。{retry}')

    def _start(self, now):
        self.active = True
        self.started = self.last_seen = now
        self.restart_progress(now)

    def restart_progress(self, now):
        # 绕行可能暂时远离目标，恢复时重新建立距离基准。
        self.progress = now
        self.near_since = None
        self.closest = math.inf
        self.advanced = False
        self.stalled = False

    def _schedule_recheck(self, now):
        # 首次精标连续失败，只额外复核一次跳伞区域。重新核验玩家，远处须重新打标。
        if self.retry_jump and (self.overview_failed or (not self.coarse and self.detail_steps == 3)):
            self.retry_jump = False
            self.coarse = True
            self.remaining = 1
            self.retry_at = now + self.jump_recheck_delay
            if not self.overview_failed:
                self.detail_steps = 5
            print(f'导航：落地精标失败，停步等待 {self.jump_recheck_delay} 秒后重新核对玩家与原区域标距离。')
            return True
        # 训练岛仅为已确认且尚未完成精标的同一栋房屋安排额外复核。
        if self.waypoint is None or self.waypoint in self.excluded:
            return False
        delay = next(self.recovery_delays, None)
        if delay is None:
            return False
        self.remaining = 1
        self.retry_at = now + delay
        print(f'导航：暂未恢复跟标，停步等待 {delay} 秒后复核原屋顶 {self.waypoint}。')
        return True

    def marked(self, target, now, *, map_retry=False):
        self.active = False
        self.retry_at = now + 3
        # 正式局换楼时，地图复核失败不等同于走访了一栋楼。首标和训练岛另有复核策略。
        if map_retry and target is None and not self.coarse and self.has_detail:
            self.map_misses += 1
            if self.map_misses < 3:
                print(f'导航：换楼标点未确认（{self.map_misses}/3），停步 3 秒后重新核对地图。')
                return
            self.remaining = 0
            print('导航：换楼连续 3 次未确认新标，停步，不追旧标。')
            return
        self.map_misses = 0
        self.remaining -= 1
        if target is not None:
            self.visual_fallback = False
            self.overview_failed = False
            self.waypoint = target.world
            self.coarse_mark = target.world if self.coarse else None
            if not self.coarse:
                self.retry_jump = False
                self.detail_steps = 6
                self.has_detail = True
                self.excluded.append(target.world)
            self._start(now)
        elif not self.remaining and not self._schedule_recheck(now):
            if self.visual_fallback:
                print('导航：换位后仍未确认新标，继续沿可见空地寻找建筑。')
            elif self.solo_jump and self.overview_failed and not self.has_detail:
                self.visual_fallback = True
                print('导航：落地定位重试用尽，优先复核前方建筑，未发现时沿空旷处步行。')
            else:
                print('导航：标点重试用尽，停步，不追旧标或搜索附近建筑。')

    def exclude_combat_time(self, elapsed):
        """停步交战不消耗跟标和找门时间，也不能充当连续到达证据。"""
        if self.active:
            self.started += elapsed
            self.progress += elapsed
            self.last_seen += elapsed
            self.near_since = None
        elif self.at_house:
            self.search.deadline += elapsed
            self.search.limit += elapsed
            self.search.door_progress += elapsed
            self.search.last_near = -math.inf

    def follow(self, now, distance, visible, *, aligned=True):
        if not self.active:
            return False
        if visible:
            self.last_seen = now
        # 不能把单独的小地图亮点或非有限的模板结果当成到达证据。
        if not visible or distance is None or not math.isfinite(distance) or distance < 0:
            distance = None
        if self.coarse and self.coarse_radius is None and distance is not None:
            # 近处落地也要先有接近进展；已在 30 像素内时不为凑距离越过图钉。
            self.coarse_radius = min(65, max(30, distance - 6))
            print(f'导航：落地初标距离 {distance:.1f} 像素，接近到 {self.coarse_radius:.1f} 像素后复核。')
        # 临时丢标、无法测距或转向时没有连续前进证据，不能因此后退。
        if distance is None or not aligned:
            self.progress = now
            self.advanced = False
        if distance is not None and distance < self.closest - 1.5:
            self.advanced = self.closest < math.inf
            self.closest = distance
            self.progress = now
        # 区域标只需进入附近，不必跑到图钉下才重新开图。
        if distance is None or distance > (self.coarse_radius if self.coarse else 20) or (not self.coarse and not aligned):
            self.near_since = None
        elif self.near_since is None:
            self.near_since = now
        arrived = self.near_since is not None and now - self.near_since >= .6
        # 跟标本身没有截止时间。距离停滞只请求脱困，绝不据此放弃当前标点。
        self.stalled = (distance is not None and aligned and self.near_since is None
                        and now - self.progress >= 6)
        if arrived or now - self.last_seen >= 7:
            self.active = False
            if not arrived:
                print('导航：连续 7 秒未见黄标。')
            if self.coarse:
                self.retry_at = now
                if arrived:
                    self.begin_detail()
                elif self.remaining:
                    print('导航：停步开全图复核区域标距离。')
                elif not self._schedule_recheck(now):
                    print('导航：区域标重试用尽，停步，不搜索附近建筑。')
            elif arrived:
                # 到达屋顶标并不代表已进屋。保留这个目标，给门和外墙识别留出时间。
                self.search = EntranceSearch(now)
                print('导航：已接近并对准房屋标点，开始寻找该楼入口。')
            else:
                self.retry_at = now + 1
                print('导航：房屋标点丢失，停步。' + ('准备重选。' if self.remaining else '重试用尽。'))
        return self.active

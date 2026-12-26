"""落地后重新定位、缩放和标记房区。区域标引路，接近后再选屋顶。"""
from dataclasses import dataclass
import math

import cv2
import numpy as np
import win32api
import win32con
import win32gui

from core.display import map_to_virtual, map_view
from core.map_vision import player_position


@dataclass(frozen=True)
class House:
    pixel: tuple        # 当前视口内实际右键位置
    world: tuple        # 全图坐标，跨缩放记录已选点
    point_id: int | None = None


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
    return best[1]


def roofs(image):
    # 低饱和的奶白屋顶与偏黄屋顶。屋顶必须有实心内部，细路、字形、图钉不能成为落点。
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (12, 16, 150), (37, 148, 255))
    pins = cv2.inRange(hsv, (18, 150, 145), (37, 255, 255))
    mask[cv2.dilate(pins, np.ones((5, 5), np.uint8)) != 0] = 0
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    result = []
    for i, ((x, y, w, h, area), center) in enumerate(zip(stats[1:], centers[1:]), 1):
        if not (3 <= min(w, h) and max(w, h) <= 62 and max(w, h) <= 4 * min(w, h)
                and area >= max(9, .45 * w * h)):
            continue
        patch = (labels[y:y+h, x:x+w] == i).astype(np.uint8)
        depth = cv2.distanceTransform(np.pad(patch, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        if depth.max() < 2 or (area > 60 and depth.max() < 3):
            continue
        cx, cy = map(round, center)
        if depth[cy-y, cx-x] < 2:  # L 形楼的质心可能在楼外。
            dx, dy = cv2.minMaxLoc(depth)[3]
            cx, cy = int(x + dx), int(y + dy)
        result.append((cx, cy))
    return result


def choose_house(image, player, origin, scale, points, excluded):
    """以本帧玩家为原点选实际屋顶，不点击一组建筑之间的空地。"""
    if not math.isfinite(scale) or scale <= 1:
        return None

    def eligible(world):
        return (max(8, 32 / scale) <= math.dist(origin, world) <= 105
                and all(math.dist(world, old) >= 8 for old in excluded))

    def visible(x, y):
        return 20 <= x < image.shape[1] - 20 and 30 <= y < image.shape[0] - 20

    houses = [(p['x'], p['y'], p['id']) for p in points if p.get('kind') == 'house']
    nearby = [xy for xy in roofs(image) if visible(*xy) and math.dist(xy, player) <= 120 * scale]
    choices = []
    for x, y in nearby:
        world = (origin[0] + (x - player[0]) / scale, origin[1] + (y - player[1]) / scale)
        if not eligible(world):
            continue
        # 只用同图的房区作先验，BP、厕所、经验点都不是房屋证据。
        known = min(((math.dist(world, (hx, hy)), ident) for hx, hy, ident in houses),
                    default=(math.inf, None))
        neighbors = sum(3 <= math.dist((x, y), other) <= 12 * scale for other in nearby)
        if not neighbors and known[0] > 9:
            continue
        score = math.dist(origin, world) - min(3, neighbors) * 1.5 - (6 if known[0] <= 9 else 0)
        choices.append((score, House((x, y), world, known[1] if known[0] <= 9 else None)))
    if choices:
        return min(choices, key=lambda c: c[0])[1]


def yellow_count(image, pixel):
    x, y = pixel
    hsv = cv2.cvtColor(image[max(0, y-28):y+10, max(0, x-14):x+15], cv2.COLOR_BGR2HSV)
    return cv2.countNonZero(cv2.inRange(hsv, (18, 145, 145), (37, 255, 255)))


class LandingMap:
    def __init__(self, bot):
        self.bot = bot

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
            if win32gui.GetCursorPos() != point:
                print('房区标点：光标不在预定位置，取消缩放。')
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
                return None
            # 游戏内十字线和指针会覆盖目标本身。用外围地形复核，仍拒绝拖动后的旧坐标。
            roi = np.s_[max(0, y-48):y+49, max(0, x-48):x+49]
            diff = cv2.absdiff(image[roi], fresh[roi])
            yy, xx = np.ogrid[:diff.shape[0], :diff.shape[1]]
            outer = (abs(xx - min(48, x)) > 4) & (abs(yy - min(48, y)) > 4)
            outer &= (abs(xx - min(48, x)) > 20) | (abs(yy - min(48, y)) > 20)
            if diff[outer].mean() < 8:
                return action

        if not self._ready() or not self.bot._click_verified_action(action, info, verify, button='right', direct=True):
            print(f'房区标点：地图、窗口或光标复核未通过，未发送右键，目标 {target.pixel}。')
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
        bot = self.bot
        image, info = self._sample()
        if info is None or not self._ready():
            return None
        if image is None:
            bot._ground_press('m')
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
            bot._ground_press('delete')
            if not self._wheel(info, center, -12):
                return None
            base, current = self._sample(.35)
            origin = player_position(base) if base is not None and current == info else None
            if origin is None:
                print('落地：未确认唯一玩家图标，未放大、未标点。')
                return None
            if route.coarse:
                # 丢标不等于到达。全图确认仍在远处时只恢复原跳伞区域标。
                if math.dist(origin, route.waypoint) > 24:
                    target = House(route.waypoint, route.waypoint)
                    return target if self._mark(base, info, target) else None
                route.begin_detail()
            excluded = route.excluded
            anchor = route.waypoint if route.waypoint is not None else origin
            print(f'落地：已定位玩家 {tuple(map(round, origin))}，在标点 {tuple(map(round, anchor))} 放大地图搜索房区。')
            zoomed = True
            self._partial_zoom = 0
            if self._wheel(info, anchor, 6):
                detail, current = self._sample(.4)
                if current != info:
                    return None
            elif self._partial_zoom:
                detail = None
            else:
                return None
            player = player_position(detail) if detail is not None else None
            scale = zoom_ratio(base, origin, detail, player) if player is not None else None
            target = choose_house(detail, player, origin, scale, bot.target_points, excluded) if scale else None
            if target is None:
                print('落地：放大图未确认玩家、倍率或屋顶，不用全图房区代替单栋房屋。')
                if detail is None:
                    self._restore_overview(info, center, self._partial_zoom or 6)
                    zoomed = False
                return None
            if not self._mark(detail, info, target):
                return None
            print(f'落地：房区已重标 {tuple(map(round, target.world))}，识别倍率 {scale:.1f}×。')
            return target
        finally:
            self._restore(center, zoomed)


class HouseRoute:
    """区域标和精标独立计次；只有已验证的标记才允许导航。"""
    def __init__(self, jump=None, *, coarse=False, recovery_delays=()):
        self.excluded = [] if jump is None else [jump]
        self.entry_until = None
        self.remaining = 3
        self.retry_at = 0.
        self.active = False
        self.coarse = coarse
        self.area = None
        self.waypoint = jump
        self.coarse_mark = None  # 选中的候选屋顶不一定已成功打过初标。
        self.recovery_delays = iter(recovery_delays)

    @classmethod
    def from_jump(cls, jump, now):
        # 飞行期间已经完成首标。落地才开始地面导航计时。
        return cls.from_waypoint(jump, now)

    @classmethod
    def from_waypoint(cls, waypoint, now):
        route = cls(waypoint, coarse=True)
        route._start(now)
        return route

    @property
    def at_house(self):
        return self.entry_until is not None

    def finish_house(self, now):
        # 已精标的楼在 marked 中就记入排除表，离屋或找门超时后改选下一栋。
        self.entry_until = None
        self.retry_at = now

    def due(self, now):
        return not self.active and not self.at_house and self.remaining > 0 and now >= self.retry_at

    def begin_detail(self):
        self.coarse = False
        self.remaining = 3
        print('导航：已接近区域标，停步重新开图，放大搜索房区。')

    def _start(self, now):
        self.active = True
        self.started = self.last_seen = now
        self.restart_progress(now)

    def restart_progress(self, now):
        # 绕行可能暂时远离目标，重新建立距离基准，但不延长单点总时限。
        self.progress = now
        self.near_since = None
        self.closest = math.inf

    def _schedule_recheck(self, now):
        # 仅为已确认且尚未完成精标的同一栋房屋安排额外复核，不重新选区。
        if self.waypoint is None or self.waypoint in self.excluded:
            return False
        delay = next(self.recovery_delays, None)
        if delay is None:
            return False
        self.remaining = 1
        self.retry_at = now + delay
        print(f'导航：暂未恢复跟标，停步等待 {delay} 秒后复核原屋顶 {self.waypoint}。')
        return True

    def marked(self, target, now):
        self.remaining -= 1
        self.active = False
        self.retry_at = now + 3
        if target is not None:
            self.waypoint = target.world
            self.coarse_mark = target.world if self.coarse else None
            if not self.coarse:
                self.excluded.append(target.world)
            self._start(now)
        elif not self.remaining and not self._schedule_recheck(now):
            print('导航：标点重试用尽，停步，不追旧标或搜索附近建筑。')

    def exclude_combat_time(self, elapsed):
        """停步交战不消耗跟标和找门时间，也不能充当连续到达证据。"""
        if self.active:
            self.started += elapsed
            self.progress += elapsed
            self.last_seen += elapsed
            self.near_since = None
        elif self.at_house:
            self.entry_until += elapsed

    def follow(self, now, distance, visible, *, aligned=True):
        if not self.active:
            return False
        if visible:
            self.last_seen = now
        # 不能把单独的小地图亮点或非有限的模板结果当成到达证据。
        if not visible or distance is None or not math.isfinite(distance) or distance < 0:
            distance = None
        if distance is not None and distance < self.closest - 4:
            self.closest = distance
            self.progress = now
        # 区域标只需进入附近，不必跑到图钉下才重新开图。
        if distance is None or distance > (65 if self.coarse else 20) or (not self.coarse and not aligned):
            self.near_since = None
        elif self.near_since is None:
            self.near_since = now
        arrived = self.near_since is not None and now - self.near_since >= .6
        stalled = (self.coarse or self.closest < math.inf) and now - self.progress >= 14
        lost = now - self.last_seen >= 7
        if arrived or stalled or lost or now - self.started >= 55:
            self.active = False
            if not arrived:
                reason = '连续 7 秒未见黄标' if lost else '14 秒无测距进展' if stalled else '跟标满 55 秒'
                reading = '未知' if distance is None else f'{distance:.1f} 像素'
                print(f'导航：{reason}，当前小地图距离 {reading}。')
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
                self.entry_until = now + 20
                print('导航：已接近并对准房屋标点，开始寻找该楼入口。')
            else:
                self.retry_at = now + 1
                print('导航：房屋标点丢失或无进展，停步。' + ('准备重选。' if self.remaining else '重试用尽。'))
        return self.active

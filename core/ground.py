"""地面视觉：交互提示和短程避障，不读取游戏内部状态。"""
import time

import cv2
import numpy as np


def damage_flash(frame):
    """血条剩余段右侧的瞬时红色扣血段，开大地图时也可见。"""
    if frame.shape != (1080, 1920, 3) or frame.dtype != np.uint8:
        return False
    bar = frame[1024:1054, 754:1166]
    b, g, r = bar[9:20].mean(axis=0).T
    red = (r > 165) & (b < 75) & (g < 65)
    if red.sum() < 8:
        return False
    # 短暂压缩噪点或孤立红色图标不能接管移动；两种武器布局相差三行。
    edges = np.flatnonzero(np.diff(red, prepend=False, append=False))
    for left, right in edges.reshape(-1, 2):
        if left < 12 or right-left < 8:
            continue
        if not (g[left-12:left-2].mean() > 120 and r[left-12:left-2].mean() > 165):
            continue
        segment = bar[:, left+1:right-1, 2]
        for top in (6, 3):
            if (segment[top:top+20].mean() > 165 and segment[top-2:top].mean() < 145
                    and segment[top+20:top+22].mean() < 145):
                return True
    return False


class DamageDodge:
    """只对一次扣血的上升沿避让；开图中断信号须等到关图后的新地面帧。"""
    def __init__(self):
        self.until = self.map_safe_at = self.pending_until = 0.
        self.side = 'a'
        self.visible = False

    def map_hit(self, now):
        self.pending_until = now + .65
        self.map_safe_at = now + 3

    def update(self, frame, now, *, menu, fresh):
        if menu or not fresh:
            was_moving = bool(self.until)
            self.until = 0.
            self.visible = False
            return 'stop' if was_moving else None
        hit = damage_flash(frame)
        start = (hit and not self.visible) or now < self.pending_until
        self.visible = hit
        self.pending_until = 0.
        if now < self.until:
            return 'move'
        if start:
            self.side = 'd' if self.side == 'a' else 'a'
            self.until = now + .95
            self.map_safe_at = now + 3
            return 'start'
        if self.until:
            self.until = 0.
            return 'stop'


class OpenEntrance:
    """跟标时即使没有门提示，也可用室外到室内的地面变化发起停步复核。"""
    def __init__(self):
        self.bright_at = self.inside_at = None

    def update(self, frame, now, hand):
        from core.buildings import indoors
        previous, self.inside_at = self.inside_at, None
        if frame.shape != (1080, 1920, 3):
            return False
        floor = cv2.cvtColor(frame[740:962:4, 360:1290:4], cv2.COLOR_BGR2GRAY)
        if floor.mean() >= 100 and (floor > 125).mean() > .2:
            self.bright_at = now
            return False
        if (self.bright_at is None or now-self.bright_at > 5 or not hand
                or not 4 < floor.std() < 24 or (floor > 95).mean() > .05 or not indoors(frame)):
            return False
        self.inside_at = now
        return previous is not None and 0 < now-previous <= .45


def nearest_group(boxes, height):
    """同类框越高通常越近；高度差在 10% 内视为同一距离，减少检测抖动引起的切换。"""
    if len(boxes) < 2:
        return boxes
    cutoff = .9 * max(map(height, boxes))
    return [box for box in boxes if height(box) >= cutoff]


def _match(region, template):
    h, w = template.shape
    if region.shape[0] < h or region.shape[1] < w:
        return 0.
    return cv2.minMaxLoc(cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED))[1]


def _letter_edges(gray):
    # 去掉门板、室外亮地面等低频背景，保留白色描边文字。
    return cv2.subtract(gray, cv2.GaussianBlur(gray, (0, 0), 2.))


def door_candidate(x1, y1, x2, y2, height):
    """只让接近地面的竖框引导移动。贴门时上下可能被截断，实际交互仍由提示决定。"""
    w, h = x2 - x1, y2 - y1
    if h <= .10 * height or w < .15 * h:
        return False
    # 顶沿出画的封板窗也会很大；只有底沿足够低才放宽近门的宽高比。
    if y2 >= .80 * height:
        clipped = h > .60 * height and (y1 <= .02 * height or y2 >= .98 * height)
        return w <= (1.1 if clipped else .60) * h
    # 没有近地证据时，窄门至少中心要够低，偏宽的框则要求顶沿也够低。
    return w <= .60 * h and (y1 if w > .50 * h else y1 + h/2) >= .43 * height


def stair_center(frame, box):
    """只检查竖框下方：多层横沿要跨过门心，不能把单独的窗台当作踏步。"""
    height, width = frame.shape[:2]
    x, w, h = box['x'], box['w'], box['h']
    bottom = box['y'] + h/2
    if not (.18*height < h < .72*height and .24*h <= w <= .60*h
            and .54*height <= bottom < .86*height and w < x < width-w):
        return None
    x0, x1 = max(0, round(x-1.4*w)), min(width, round(x+1.4*w))
    y0, y1 = round(bottom-.03*h), min(height, round(bottom+.55*h))
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (224, 120), interpolation=cv2.INTER_AREA)
    lines = cv2.createLineSegmentDetector().detect(small)[0]
    if lines is None:
        return None
    levels = []
    for a, b, c, d in lines[:, 0]:
        left, right = sorted((a, c))
        if (right-left >= 55 and left < 101 and right > 123 and abs(b-d) < .24*(right-left)
                and 3 < left and right < 221):
            levels.append(((b+d)/2, (left+right)/2))
    steps = []
    for y, cx in sorted(levels):
        if not steps or y-steps[-1][0] >= 10:
            steps.append((y, cx))
    if (len(steps) < 3 or steps[0][0] > 40 or steps[-1][0]-steps[0][0] < 35
            or np.ptp([cx for _, cx in steps]) > 48):
        return None
    return float(x0 + np.mean([cx for _, cx in steps[-2:]]) * (x1-x0)/224)


class DoorTrack:
    """短时复核门槛附近的纹理。跟踪帧不能更新模板或延长跟踪时限。"""
    def __init__(self):
        self.patch = None

    def update(self, frame, door, now):
        height, width = frame.shape[:2]
        if door is not None:
            self.patch = None
            x, w, h = door['x'], door['w'], door['h']
            bottom = door['y'] + h/2
            if not (.16*height <= h <= .8*height and w < x < width-w and bottom < .94*height):
                return door
            self.left, self.top = round(x-.75*w), max(0, round(bottom-.4*h))
            region = frame[self.top:round(bottom+.12*h), self.left:round(x+.75*w)]
            patch = cv2.cvtColor(region[::3, ::3], cv2.COLOR_BGR2GRAY)
            if patch.std() >= 9:
                self.patch, self.box, self.seen = patch, door, now
            return door
        if self.patch is None or not 0 < now-self.seen <= .45:
            return None
        ph, pw = self.patch.shape
        x0, y0 = max(0, self.left-2*pw), max(0, self.top-ph)
        area = frame[y0:self.top+4*ph:3, x0:self.left+5*pw:3]
        if area.shape[0] < ph or area.shape[1] < pw:
            return None
        gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
        _, score, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(gray, self.patch, cv2.TM_CCOEFF_NORMED))
        if score < .82:
            self.patch = None
            return None
        dx = x0+3*u-self.left
        found = dict(self.box, x=self.box['x']+dx, y=self.box['y']+y0+3*v-self.top)
        if 'stairs' in found:
            found['stairs'] += dx
        return found


def ground_level_doors(doors):
    """同排的竖窗也像门；相邻且顶沿接近时，保留更接近地面的框。"""
    def higher(a, b):
        height = b['h']
        spacing = abs(a['x'] - b['x'])
        top_gap = (b['y'] - height/2) - (a['y'] - a['h']/2)
        # 斜视时窗顶可能明显高于门顶；只对更矮却不更窄的框放宽容差。
        return (.6 * height < spacing < 2.5 * height and .55 * height < a['h'] < .88 * height
                and (abs(top_gap) < .09 * height or (0 < top_gap < .25 * height and a['w'] >= b['w']))
                and a['y'] + a['h']/2 < b['y'] + .34 * height)

    return [a for a in doors if not any(higher(a, b) for b in doors)]


def marked_entrance(walls, doors, width, approaching):
    """对准精标后先锁定正前方的楼；保持距离绕楼时允许入口出现在侧面。"""
    def offset(box):
        return abs(box['x'] - width / 2)

    if approaching:
        walls = [box for box in walls if offset(box) <= max(width * .18, box['w'] / 2)]
        doors = [box for box in doors if offset(box) <= width * .18]
    wall = min(walls, key=offset, default=None)
    if wall and approaching:
        doors = [box for box in doors if abs(box['x'] - wall['x']) <= (wall['w'] + box['w']) / 2]
    return wall, min(ground_level_doors(doors), key=offset, default=None)


class DoorPrompt:
    """按亮色按键字形的实际尺寸寻找右侧的完整动词，不能把「关闭门」当作推门。"""
    def __init__(self, key, push, close):
        self.key, self.push, self.close = [cv2.cvtColor(t, cv2.COLOR_BGR2GRAY) if t is not None else None
                                           for t in (key, push, close)]

    def read(self, frame):
        if self.key is None or self.push is None:
            return None
        h, w = frame.shape[:2]
        roi = frame[int(.3*h):int(.76*h), int(.31*w):int(.82*w)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, _, stats, _ = cv2.connectedComponentsWithStats(cv2.inRange(gray, 170, 255))
        # F 模板中的亮字宽 8 高 16；从字形估计横纵缩放，兼容非 16:9 裁剪。
        for x, y, bw, bh, area in stats[1:]:
            if not (8 <= bh <= 32 and .30*bh <= bw <= .87*bh and .16 <= area/(bw*bh) <= .67):
                continue
            if x < bw or y < bh//2 or gray[y:y+bh, x-bw:x].mean() > 115:
                continue
            key_roi = gray[max(0, y-bh//2):y+bh*3//2, x-bw:x+2*bw]
            key = cv2.resize(self.key[6:30, 12:28], (2*bw, round(1.5*bh)))
            if _match(key_roi, key) < .68:
                continue
            text = gray[max(0, y-bh):y+2*bh, x+2*bw:x+19*bw]
            letters = _letter_edges(text)
            for label, template in (('close', self.close), ('push', self.push)):
                if template is None:
                    continue
                # 部分界面只放大键帽，不同步放大动词。
                if _match(letters, _letter_edges(template)) >= .80:
                    return label
                for scale in (1., 1.08, .92, .84, 1.16):
                    size = (round(template.shape[1]*bw/6*scale), round(template.shape[0]*bh/12))
                    if _match(letters, _letter_edges(cv2.resize(template, size))) >= .77:
                        return label
        return None


class DoorEntry:
    """开门与穿门分开验证。关门提示在门两侧都会出现，不能据此断言已入室。"""
    def __init__(self, now, *, pushed=False, approaching=False, inspecting=False):
        self.phase = 'opening' if pushed else 'confirm_open'
        self.approaching = approaching or pushed
        self.deadline = now + 1.2
        self.before = None
        self.inside_frames = int(inspecting)
        self.close_frames = 0
        self.check_close_until = 0.
        if inspecting:
            self.phase = 'inspect'
        self.started = None
        self.turns = 0
        self.next_turn = now

    def interrupt(self, now):
        """菜单打断穿门后只允许停步复核；不续走、转向或补按交互键。"""
        if self.phase != 'recover':
            if self.started is None or now - self.started < .55:
                return False
            self.phase, self.deadline = 'recover', now + 2.
            self.inside_frames = 0
        return now < self.deadline

    @staticmethod
    def _sides(frame):
        gray = cv2.cvtColor(cv2.resize(frame, (240, 135), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        return gray[42:98, 24:76], gray[42:98, 160:210]

    @classmethod
    def moved(cls, before, frame):
        sides = cls._sides(frame)
        scores = [_match(a, b[2:-2, 2:-2]) for a, b in zip(sides, before)
                  if min(a.std(), b.std()) > 5]
        return bool(scores) and min(scores) < .92

    def update(self, prompt, now, frame):
        from core.buildings import indoors
        if self.phase == 'recover':
            if now >= self.deadline or not self.moved(self.before, frame) or not indoors(frame):
                return 'cancel'
            self.inside_frames += 1
            return 'inside' if self.inside_frames >= 2 else 'wait'
        if self.phase == 'closing':
            # 推门重新出现才是明确反馈。提示丢失或动画超时都不再按 F。
            return 'inside' if prompt == 'push' or now >= self.deadline else 'wait'
        if self.phase == 'inspect' and now >= self.deadline:
            return 'retry'
        if self.phase == 'opening':
            if now > self.deadline:
                return 'retry'
            if prompt != 'close':
                return 'wait'
        if self.phase == 'confirm_open' and (prompt != 'close' or now > self.deadline):
            return 'cancel'
        if self.phase in ('opening', 'confirm_open'):
            if not self.approaching:
                # 启动时可能已在敞开的门旁。不要朝外走，也不自动关门。
                self.phase, self.deadline = 'inspect', now + .8
            else:
                self.phase, self.started = 'cross', now
                self.before = self._sides(frame)
                return 'walk'
        if self.phase == 'cross':
            if prompt == 'push':
                return 'retry'
            elapsed = now - self.started
            if elapsed < .55:
                return 'walk'
            if not self.moved(self.before, frame):
                return 'walk' if elapsed < 1.05 else 'blocked'
            inside = indoors(frame)
            if elapsed < 1.20 and not inside:
                return 'walk'
            self.phase, self.deadline = 'inspect', now + 2.0
            self.next_turn = now + .32
            # 越过门槛时提示可能短暂消失，停步等它重新出现，不转头找另一扇门。
            if inside and prompt is None:
                self.check_close_until = now + .5
        else:
            inside = indoors(frame)
        self.inside_frames = self.inside_frames + 1 if inside else 0
        # 只处理刚穿过的门。启动时已在室内、转头后看到其它门都不能按 F。
        can_close = (inside and self.started is not None and now - self.started <= 1.8
                     and not self.turns and prompt == 'close')
        self.close_frames = self.close_frames + 1 if can_close else 0
        if self.inside_frames >= 2:
            if self.close_frames >= 2:
                self.phase, self.deadline = 'closing', now + .9
                return 'close'
            if prompt != 'push' and now < self.check_close_until:
                return 'wait'
            return 'inside'
        if not self.inside_frames and self.approaching and now >= self.next_turn and self.turns < 3:
            self.next_turn = now + .45
            self.turns += 1
            return 'turn'
        return 'wait'


def _route_gray(frame):
    small = cv2.resize(frame, (240, 135), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def detour_side(gray):
    """从近到远比较两侧的连续走廊。边缘密度只是障碍代价，不代表实际深度。"""
    # 中间被自身遮挡，右下有小地图。每侧分六段、四列，近端从靠角色的一列开始。
    def cost(strip):
        edges = cv2.Canny(cv2.GaussianBlur(strip, (3, 3), 0), 40, 100)
        grid = cv2.resize(edges, (4, 6), interpolation=cv2.INTER_AREA).astype(float)
        costs = np.array([0., np.inf, np.inf, np.inf])
        for row in grid[::-1]:
            # 每段只能直行或横向改变一列；避免把互不连通的几块空地算成通路。
            prev = np.pad(costs, 1, constant_values=np.inf)
            costs = row + np.minimum(costs, 8 + np.minimum(prev[:-2], prev[2:]))
        return costs.min()

    left = cost(gray[46:100, 30:86][:, ::-1])
    right = cost(gray[46:100, 154:210])
    return 'a' if left <= right else 'd'


def _low_obstacle(gray):
    """返回横沿的明暗方向、横杆数和顶行，供短退时复核；不确定返回 None。"""
    smooth = cv2.GaussianBlur(gray, (5, 3), 0)
    dy = cv2.Sobel(smooth, cv2.CV_16S, 0, 1)

    def horizontal(mask):
        # 透视下两肩的同一条边不在同一行。仅纵向容差两像素，不补水平断口。
        spread = cv2.dilate(mask.astype(np.uint8), np.ones((5, 1), np.uint8))
        hits = (spread[:, 76:108].mean(1) > .55) & (spread[:, 132:164].mean(1) > .55)
        changes = np.diff(hits[42:111].astype(np.int8), prepend=0, append=0)
        return 42 + (np.flatnonzero(changes > 0) + np.flatnonzero(changes < 0) - 1) // 2

    light, dark = horizontal(dy > 100), horizontal(dy < -100)
    if len(light) != len(dark) or len(light) not in (1, 2):
        return None
    sign = 1 if light[0] < dark[0] else -1
    tops, bottoms = (light, dark) if sign == 1 else (dark, light)
    top = tops[0]
    if not 64 <= top <= 90:
        return None
    if len(tops) == 1:
        if not 6 <= bottoms[0] - top <= 27:
            return None
    elif not (14 <= tops[1] - top <= 32 and all(4 <= b - a <= 7 for a, b in zip(tops, bottoms))):
        # 两条带须是分开的同向细杆，不接受多层窗格或单条细缝。
        return None

    # 用未模糊的原列确认中间有实体，而非草地纹理或被平滑连起来的字幕。
    for a, b in zip(tops, bottoms):
        mid = gray[a+2:b-1].mean(0)
        contrast = np.minimum(sign * (mid - gray[a-5:a-2].mean(0)),
                              sign * (mid - gray[b+2:b+5].mean(0)))
        if min((contrast[x:x+32] > 25).mean() for x in (76, 132)) <= .55:
            return None
    # 栏顶上方和双杆之间都应有净空，不能把密集竖格当作少量支柱。
    gaps = [smooth[42:top-3]]
    if len(tops) == 2:
        gaps.append(smooth[bottoms[0]+3:tops[1]-2])
    for gap in gaps:
        edges = cv2.Canny(gap, 40, 100)
        if max(edges[:, 76:108].mean(), edges[:, 132:164].mean()) >= 34:
            return None
    return sign, len(tops), top


def open_landing_lane(frame, prefer=None):
    """只按当前帧确认落地后的短程通路；原方向也须重新通过检查。"""
    gray = _route_gray(frame)
    if _low_obstacle(gray) is not None:  # 近身横沿已跨过两肩，不尝试斜穿。
        return None

    # 小地图左缘约 x=178，连边框一起避开；在各自的裁剪内计算邻域差。
    clear = {}
    for key, left, right in (('w', 96, 144), ('a', 64, 96), ('d', 144, 176)):
        lane = gray[64:104, left:right]
        if not 20 < lane.mean() < 235:
            continue
        if not all(3 < part.std() < 34 for part in (lane[:20], lane[20:])):
            continue  # 近、远两段都须有可辨纹理，且不能明暗分裂过大。
        # 3×3 邻域全平或反差过大时，既看总占比，也拦截横贯、纵贯的窄障碍。
        contrast = cv2.morphologyEx(lane, cv2.MORPH_GRADIENT, None)
        suspect = (contrast == 0) | (contrast > 55)
        density = suspect.mean()
        if density < .12 and max(suspect.mean(0).max(), suspect.mean(1).max()) < .45:
            clear[key] = density
    if prefer in clear:
        return prefer
    if 'w' in clear:
        return 'w'
    return min(clear, key=clear.get, default=None)


class LocalRoute:
    """卡住先后退看路。一次受阻最多翻越一次、左右各绕一次。"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.sample_at = self.not_before = self.until = 0.
        self.still = self.moving = self.attempt = 0
        self.can_vault = True
        self.near_bar = None
        self.back_started = 0.
        self.side = None
        self.backing = self.blocked = False

    def _vault(self, now):
        # 仅返回一帧。调用方先松 S、横移键，再按 W 和空格。
        self.backing = self.can_vault = False
        self.near_bar = None
        self.until = 0.
        self.not_before = now + .9
        return 'vault'

    def update(self, frame, now, forward, *, stuck=False, allow_vault=True):
        """外部确认的停滞可跳过采样，但不能打断正在执行的后退或侧移。"""
        if not forward:
            self.reset()
            return None
        if self.blocked:
            return 'blocked'
        if self.backing:
            self.can_vault = self.can_vault and allow_vault
            if now < self.until:
                # 贴栏时完整后退会让横沿退出视野。在仍够得着时用新帧复核，
                # 丢失、换景或采样过迟都不能凭旧画面起跳。
                if (self.can_vault and self.near_bar is not None
                        and self.back_started + .1 <= now <= self.back_started + .3):
                    current = _low_obstacle(_route_gray(frame))
                    if (current is not None and current[:2] == self.near_bar[:2]
                            and abs(current[2] - self.near_bar[2]) <= 5):
                        return self._vault(now)
                    self.near_bar = None
                return 'back'
            self.backing = False
            if not self.attempt:
                gray = _route_gray(frame)
                if self.can_vault and _low_obstacle(gray) is not None:
                    return self._vault(now)
                self.side = detour_side(gray)
            else:
                self.side = 'd' if self.side == 'a' else 'a'
            self.attempt += 1
            self.until = now + (.85 if self.attempt == 1 else 1.5)
            return self.side
        if self.until:
            if now < self.until:
                return self.side
            self.until = 0.
            self.not_before = now + .4
            return 'resume'
        if not stuck and not self._stationary(frame, now):
            return None
        if self.attempt >= 2:
            self.blocked = True
            return 'blocked'
        self.previous = None
        self.still = self.moving = 0
        self.can_vault = self.can_vault and allow_vault
        self.backing = True
        self.back_started = now
        self.near_bar = _low_obstacle(_route_gray(frame)) if self.can_vault and not self.attempt else None
        self.until = now + .85
        return 'back'

    def _stationary(self, frame, now):
        if now < self.not_before or (self.previous is not None and now-self.sample_at < .25):
            return False
        # 排除第三人称角色、天空、罗盘及小地图。静止时容许微小的镜头抖动。
        gray = _route_gray(frame)
        lanes = (gray[51:102, 30:77], gray[51:102, 159:196])
        old, self.previous = self.previous, lanes
        gap, self.sample_at = now-self.sample_at, now
        if old is None or gap > .85:
            self.still = self.moving = 0
            return False
        scores = [_match(a, b[2:-2, 2:-2]) for a, b in zip(lanes, old) if min(a.std(), b.std()) > 5]
        self.still = self.still + 1 if scores and min(scores) >= .90 else 0
        # 一次镜头晃动不算脱困；前进期间连续看见明显位移才恢复尝试次数。
        self.moving = self.moving + 1 if scores and max(scores) < .60 else 0
        if self.moving >= 3:
            self.attempt = 0
            self.can_vault = True
        return self.still >= 4


def room_view(frame):
    """进门朝向的低分辨率参照，避开罗盘、小地图和底部状态栏。"""
    gray = _route_gray(frame)
    view = gray[46:110, 36:173]
    return view.copy() if view.std() > 8 else None


def _same_view(reference, frame):
    if reference is None:
        return False
    current = room_view(frame)
    return current is not None and _match(current, reference[4:-4, 5:-5]) >= .76


class RoomProbe:
    """沿刚才穿门的方向短探一次，换位后才能再搜；原路退回时不转镜头。"""
    def __init__(self, reference):
        self.reference = reference
        self.started = self.returning = None
        self.searched = False

    def update(self, frame, now):
        from core.buildings import indoors
        if self.searched:
            if self.returning is None:
                self.returning = now
            if now - self.returning >= 1.35 or _same_view(self.reference, frame):
                return 'stop'
            return 's' if indoors(frame) else 'stop'
        if self.started is None:
            if not _same_view(self.reference, frame) or not indoors(frame):
                return 'stop'
            self.started = now
            self.before = DoorEntry._sides(frame)
        if now - self.started < .85:
            return 'w'
        if not indoors(frame) or not DoorEntry.moved(self.before, frame):
            return 'stop'
        self.searched = True
        return 'loot'


class ShelterExit:
    """仅在确认需要转移后寻门。见到开门后的提示才迈过门槛。"""
    def __init__(self, now, entry_view=None):
        self.entry_view = entry_view
        self.reverse = False
        self.turns = 0
        self.realign_until = None
        self.candidate = None
        self.aim_dx = 0
        self.approach_until = None
        self.deadline = now + 6
        self.next_turn = now
        self.last = None
        self.pressed = False
        self.walk_until = None
        self.before = None

    def _approach(self, frame, now):
        from core.buildings import exit_opening
        if self.approach_until is not None:
            if now < self.approach_until:
                return 'approach'
            return None  # 每轮至多一次，不能仅凭亮区持续前进。
        previous, self.candidate = self.candidate, exit_opening(frame)
        if self.candidate is None:
            return None
        width = frame.shape[1]
        if previous is None or abs(previous - self.candidate) > width * .025:
            return 'wait'
        error = self.candidate - width/2
        self.candidate = None
        if abs(error) > width * .025:
            self.aim_dx = round(max(-155, min(155, error * .9)))
            return 'aim'
        self.approach_until = now + .65
        self.next_turn = self.approach_until + .25
        return 'approach'

    def update(self, prompt, now, frame):
        from core.buildings import indoors
        if frame is None:
            return 'retry'
        if self.realign_until is not None:
            if prompt == 'push' or now >= self.realign_until:
                return 'retry'
            if not _same_view(self.entry_view, frame):
                return 'wait'
            self.realign_until = None
            self.before = DoorEntry._sides(frame)
            self.walk_until = now + 1.25
            return 'reverse'
        if self.walk_until is not None:
            if prompt == 'push':
                return 'retry'
            if now < self.walk_until:
                return 'reverse' if self.reverse else 'walk'
            if not DoorEntry.moved(self.before, frame) or indoors(frame):
                return 'retry'
            return 'outside'
        if now >= self.deadline:
            return 'retry'
        if not self.turns:
            self.reverse = _same_view(self.entry_view, frame)
        if prompt is not None:
            self.candidate = None
            if self.approach_until is not None:
                self.approach_until = now
        elif not self.pressed and not self.reverse and self.entry_view is not None:
            action = self._approach(frame, now)
            if action:
                self.last = None
                return action
        stable = prompt is not None and self.last == prompt
        self.last = prompt
        if stable and prompt == 'close':
            # 门提示也会出现在角色身后。若从入室视角只转了一两步就看到提示，
            # 先还原视角并重新核对室内参照，不能朝着房内的箱子和窗户走。
            if self.reverse and self.turns:
                self.realign_until = now + 1.0
                return 'realign'
            self.before = DoorEntry._sides(frame)
            self.walk_until = now + 1.25
            return 'reverse' if self.reverse else 'walk'
        if stable and prompt == 'push' and not self.pressed:
            self.pressed = True
            return 'open'
        if prompt is None and not self.pressed and now >= self.next_turn:
            self.turns += 1
            if self.turns > 2:
                self.reverse = False
            self.next_turn = now + .48
            return 'turn'
        return 'wait'


def run_with_obstacles(bot, move, seconds):
    """跑圈、资源补点的定时跑段与地面导航使用同一避障顺序。"""
    if bot.check_interrupt() or not bot._ground_input_allowed():
        return False
    route = LocalRoute()
    started = time.monotonic()
    held = {'shift', 'w'}
    try:
        move('shift', True)
        move('w', True)
        while time.monotonic() - started < seconds:
            if bot.check_interrupt() or not bot._ground_input_allowed():
                return False
            frame, _ = bot.capture_game_screen()
            if frame is None or not bot._ground_input_allowed() or bot.check_interrupt():
                return False
            action = route.update(frame, time.monotonic(), True)
            if action == 'blocked':
                return False
            if action in ('back', 'a', 'd', 'resume', 'vault'):
                if action in ('resume', 'vault'):
                    desired = {'shift', 'w'}
                else:
                    desired = {'s' if action == 'back' else action}
                for key in held - desired:
                    move(key, False)
                for key in desired - held:
                    held.add(key)
                    move(key, True)
                held = desired
                if action == 'vault':
                    if bot.check_interrupt() or bot._ground_press('space') is False:
                        return False
            time.sleep(.12)
        return not bot.check_interrupt()
    finally:
        for key in held:
            move(key, False)

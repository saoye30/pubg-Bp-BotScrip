"""地面视觉：交互提示和短程避障，不读取游戏内部状态。"""
import time

import cv2
import numpy as np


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
    # 避开角色。两肩外要同时看到方向一致的长横沿，且上下沿反差相反；
    # 单条地平线、墙脚、细缝和多层窗格都不足以触发翻越。
    smooth = cv2.GaussianBlur(gray, (5, 3), 0)
    dy = cv2.Sobel(smooth, cv2.CV_16S, 0, 1)

    def horizontal(mask):
        return (mask[:, 76:108].mean(axis=1) > .6) & (mask[:, 132:164].mean(axis=1) > .6)

    light, dark = horizontal(dy > 100), horizontal(dy < -100)
    rows = np.flatnonzero((light | dark)[42:111]) + 42
    gaps = np.flatnonzero(np.diff(rows) > 1)
    if len(gaps) != 1:
        return False
    top, bottom = rows[gaps[0]], rows[gaps[0] + 1]
    if not (64 <= top <= 90 and 6 <= bottom - top <= 27 and light[top] != light[bottom]):
        return False
    # 上方还要有净空，密集竖纹或杂乱边缘按不可翻越处理。
    edges = cv2.Canny(smooth[42:top-3], 40, 100)
    return max(edges[:, 76:108].mean(), edges[:, 132:164].mean()) < 25


class LocalRoute:
    """卡住先后退看路。一次受阻最多翻越一次、左右各绕一次。"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.sample_at = self.not_before = self.until = 0.
        self.still = self.moving = self.attempt = 0
        self.can_vault = True
        self.side = None
        self.backing = self.blocked = False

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
                return 'back'
            self.backing = False
            if not self.attempt:
                gray = _route_gray(frame)
                if self.can_vault and _low_obstacle(gray):
                    # 调用方在这一帧松 S、按 W 和空格；下一帧可随导航停步。
                    self.can_vault = False
                    self.until = 0.
                    self.not_before = now + .9
                    return 'vault'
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


class ShelterExit:
    """仅在确认需要转移后寻门。见到开门后的提示才迈过门槛。"""
    def __init__(self, now):
        self.deadline = now + 6
        self.next_turn = now
        self.last = None
        self.pressed = False
        self.walk_until = None
        self.before = None

    def update(self, prompt, now, frame):
        from core.buildings import indoors
        if frame is None:
            return 'retry'
        if self.walk_until is not None:
            if prompt == 'push':
                return 'retry'
            if now < self.walk_until:
                return 'walk'
            if not DoorEntry.moved(self.before, frame) or indoors(frame):
                return 'retry'
            return 'outside'
        if now >= self.deadline:
            return 'retry'
        stable = prompt is not None and self.last == prompt
        self.last = prompt
        if stable and prompt == 'close':
            self.before = DoorEntry._sides(frame)
            self.walk_until = now + 1.25
            return 'walk'
        if stable and prompt == 'push' and not self.pressed:
            self.pressed = True
            return 'open'
        if prompt is None and not self.pressed and now >= self.next_turn:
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

"""单排地面流程。只消费本帧人物框，武器状态不跨局、不跨暂停。"""
from dataclasses import replace
import time

import cv2
import win32api
import win32con
import win32gui

from core.ground import nearest_group
from core.observer import Cue, sector
from core.inventory import CALIBER, read_inventory

ROOM_STAY_SECONDS = 45.0


def cursor_visible():
    return bool(win32gui.GetCursorInfo()[0] & win32con.CURSOR_SHOWING)


def _iou(a, b):
    x, y, r, bottom = a[:4]
    u, v, s, t = b[:4]
    intersection = max(0, min(r, s)-max(x, u)) * max(0, min(bottom, t)-max(y, v))
    return intersection / ((r-x)*(bottom-y) + (s-u)*(t-v) - intersection)


def _target(boxes, w, h, *, training):
    min_height = (.035 if training else .045) * h
    candidates = [(x, y, r, b, conf) for x, y, r, b, conf in boxes
                  if .68 <= conf <= 1 and 0 <= x < r <= w and 0 <= y < b <= h
                  and min_height <= b-y <= .8*h and .13 <= (r-x)/(b-y) <= 1.4
                  and not (b > .84*h and .16*w < (x+r)/2 < .7*w)]
    candidates = nearest_group(candidates, lambda box: box[3]-box[1])
    return min(candidates, key=lambda a: (a[0]+a[2]-w)**2 + (a[1]+a[3]-h)**2, default=None)


def _close_target(boxes, w, h, first_person, cue, at):
    # 第三人称落地时自身可能尚未触底；只有同时看见独立的自身框才放行左侧截底人物。
    people = [(x, y, r, b, conf) for x, y, r, b, conf in boxes
              if .68 <= conf <= 1 and 0 <= x < r <= w and 0 <= y < b <= h
              and b-y >= .28*h and .18 <= (r-x)/(b-y) <= 1.85
              and not ((x+r)/2 > .8*w and y > .64*h)]
    own = [p for p in people if .38*w <= (p[0]+p[2])/2 <= .53*w and p[3] > .92*h]
    candidates = []
    for p in people:
        x, y, r, b, _ = p
        cx = (x+r)/2
        cropped = b > .92*h
        if not first_person:
            if .32*w < cx < .54*w and .68*h < b <= .84*h and y > .30*h:
                continue
            if b > .84*h and .16*w < cx < .7*w and not (
                    cx <= .36*w and any(_iou(p, other) < .23 and other[0] > x for other in own)):
                continue
        if b-y >= .33*h or (first_person and cropped and r-x >= .19*w):
            candidates.append(p)
    candidates = nearest_group(candidates, lambda p: p[3]-p[1])
    if (isinstance(cue, Cue) and 0 <= at-cue.at <= .8 and cue.side in ('左', '右')
            and cue.name in ('疑似枪声', '疑似脚步')):
        candidates = [p for p in candidates if sector((p[0]+p[2])/(2*w)) == cue.side] or candidates
    return min(candidates, key=lambda p: abs(p[0]+p[2]-w), default=None)


def _confirmed(previous, at, box, boxes):
    if not previous or not 0 < at-previous[0] <= .45:
        return False
    overlap = _iou(previous[1], box)
    # 旧框若更匹配另一人，不能借用那一帧确认新目标。
    return overlap >= .3 and not any(
        .68 <= other[4] <= 1 and other[2] > other[0] and other[3] > other[1]
        and _iou(previous[1], other) > overlap for other in boxes)


def _same_region(before, after, region):
    if after is None or before.shape != after.shape:
        return False
    a, b = [cv2.cvtColor(img[region], cv2.COLOR_BGR2GRAY) for img in (before, after)]
    return min(a.std(), b.std()) > 8 and cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] >= .78


def _same_item(before, after, item):
    return _same_region(before, after, (slice(item.y-12, item.y+12), slice(item.x-34, item.x+34)))


def pickup_nearby(bot, active, wait, *, solo=False, hover=False, check_only=False, menu_status=None):
    """只点 OCR 确认的附近物品行。返回最后确认的背包，读取失败或中断返回 None。"""
    attempted = []
    generation = getattr(bot, '_pause_generation', 0)

    def ready():
        return active() and cursor_visible() and generation == getattr(bot, '_pause_generation', 0)

    for step in range(6):
        if menu_status:
            menu_status(False)
        if not wait(.55 if not step else .32) or not ready():
            return None
        frame, info = bot.capture_game_screen()
        inv = read_inventory(frame)
        # 仅开包首帧允许一次延迟复核，不按第二次 Tab，不重试拾取后的未知页面。
        if step == 0 and inv is None and info and ready():
            if not wait(.2) or not ready():
                return None
            frame, current = bot.capture_game_screen()
            if info != current:
                return None
            inv = read_inventory(frame)
        if not inv or not info or not ready():
            return None
        if menu_status:
            menu_status(True)
        if inv.weapon_conflict:
            return None
        if solo and attempted and attempted[-1].name in CALIBER and not inv.equipped:
            return None  # 尚未确认装备，不继续换枪或拿错口径。
        if check_only or step == 5:
            return inv
        # 同一行未消失时跳过它，别让满包或拾取失败挡住后面的物品。
        # 只在本次开包内记忆；同一位置换了物品仍可正常拾取。
        remaining = tuple(row for row in inv.nearby if not any(
            row.name == old.name and abs(row.y - old.y) <= 8 for old in attempted))
        item = (replace(inv, nearby=remaining).next_item() if solo else
                min(remaining, key=lambda row: row.y, default=None))
        if not item:
            if hover and step == 0:
                if inv.nearby:
                    print(f'背包：附近栏已识别 {len(inv.nearby)} 行物品，均不符合拾取条件。')
                else:
                    print('背包：附近栏未识别到支持的物品。')
            return inv
        point = bot.virtual_to_real_screen(item.x, item.y, info)
        if None in point:
            return None
        if win32gui.GetCursorPos() != point:
            if hover:
                if not bot.human_move_cursor(*point) or not wait(.18) or not active() or not cursor_visible():
                    return None
            else:
                win32api.SetCursorPos(point)
        fresh, current = bot.capture_game_screen()
        # 光标仍在、物品文字未变，也不能证明期间没有换页。复核「附近」标题。
        if info != current or not _same_region(frame, fresh, (slice(48, 93), slice(90, 236))):
            if menu_status:
                menu_status(False)
            return None
        if not _same_item(frame, fresh, item):
            return None  # 换页或列表重排后，旧帧也不能再用于切枪、换弹。
        with bot._input_lock:
            if (not active() or not cursor_visible() or win32gui.GetCursorPos() != point
                    or generation != getattr(bot, '_pause_generation', 0)):
                return None
            bot.human_click(move=False, button='right')
        attempted.append(item)
        print(f'背包：右键拾取 {item.name}')
    return None


class RoomInventory:
    """只管理本次守房主动打开且已核实的背包，不把其它菜单当背包。"""
    def __init__(self, started_at=None):
        self.started_at = time.monotonic() if started_at is None else started_at
        self.owned = False
        self.next_open = 0.
        self.attempts = 0
        self.checked = False
        self.inventory = None

    def expired(self, now):
        return now - self.started_at >= ROOM_STAY_SECONDS

    def hold(self, bot, frame, now, *, solo, check_circle):
        generation = getattr(bot, '_pause_generation', 0)

        def active():
            return (bot._ground_input_allowed() and not bot.check_interrupt()
                    and generation == getattr(bot, '_pause_generation', 0))

        if not active():
            return True
        if not cursor_visible():
            self.owned = False
            if now < self.next_open:
                return True
            if check_circle:
                return False
            if self.attempts < 2:
                self.attempts += 1
                bot._ground_press('tab')
                self.owned = True
                self.next_open = now + 1.5
            return True
        if self.owned and self.checked:
            self.attempts = 0
        if not self.owned or (self.checked and not check_circle):
            return True
        if now < self.next_open - 1.05:
            return True
        inventory = read_inventory(frame)
        if inventory is None or not active() or not cursor_visible():
            self.next_open = now + 1.8
            return True
        self.attempts = 0
        if check_circle:
            bot._ground_press('tab')
            self.owned = False
            self.attempts = 0
            self.next_open = now + .45
            return True
        self.checked = True
        print('守房：背包已确认，开始检查附近物品；守房期间保持打开。')
        self.inventory = pickup_nearby(bot, active, bot._wait_while_running, solo=solo, hover=True)
        return True


class SoloPlay:
    def __init__(self, bot, observer):
        self.bot = bot
        self.observer = observer
        self.weapon = None
        self.previous = None
        self.next_loot = self.next_fire = 0.
        self.next_punch = self.switch_until = 0.
        self.waiting_hands = False
        self.hand = 'inventory'
        self.hand_at = 0.
        self.reload_sample = None
        self.shots = 0

    def active(self):
        return (not self.observer.stop.is_set() and self.bot._ground_input_allowed()
                and not self.bot.check_interrupt())

    def _wait(self, seconds):
        return not self.observer.stop.wait(seconds) and self.active()

    def _tap(self, key, *, generation=None):
        with self.bot._input_lock:
            if not self.active() or (generation is not None and generation != getattr(self.bot, '_pause_generation', 0)):
                return False
            if False in self.bot.human_key_tap(key):
                self.bot.request_stop()
                raise RuntimeError(f'单排按键失败：{key}')
            return True

    def _inventory(self, *, check_only=False, hover=False):
        def menu_status(confirmed):
            self._bag_confirmed = confirmed

        return pickup_nearby(self.bot, self.active, self._wait, solo=True, check_only=check_only,
                             hover=hover, menu_status=menu_status)

    def loot(self, *, check_only=False, room_search=False, keep_hands=False):
        """F10 只在确认进屋后传入 room_search；F8 不自动切空手。"""
        generation = getattr(self.bot, '_pause_generation', 0)
        self.reload_sample = None
        self.previous = self.weapon = None
        self.waiting_hands = False
        self.hand = 'inventory'
        self.hand_at = 0.
        self.shots = 0
        if not self.active() or cursor_visible():
            return
        if not self._tap('tab', generation=generation):
            return
        print('背包：跟标期间只确认主武器。' if check_only else '背包：已按背包键，检查可拾取物和主武器。')
        self._bag_confirmed = False
        inventory = None
        try:
            inventory = self._inventory(check_only=check_only, hover=room_search)
        finally:
            if (inventory is not None or self._bag_confirmed) and self.active() and cursor_visible():
                self._tap('tab', generation=generation)
            self.next_loot = time.monotonic() + 6
        if generation != getattr(self.bot, '_pause_generation', 0):
            return
        if inventory is None:
            print('单排：背包或拾取结果未确认，不切换武器。')
            return
        equipped = inventory.equipped
        if not equipped and not room_search:
            print('单排：未确认主武器，不开火。')
            return inventory
        if not self._wait(.4) or cursor_visible():
            return
        if not equipped:
            if keep_hands:  # 门口已经切过空手，换位后不要重复切换。
                return inventory
            if self._tap('x', generation=generation):
                print('全自动：进屋搜索后没有主武器，已按 X 切换为空手。')
                return inventory
            return
        if not self._tap(equipped[0], generation=generation):
            return
        if not self._wait(.85) or cursor_visible() or not self._tap('r', generation=generation):
            return
        self.weapon = equipped
        self.next_fire = time.monotonic() + 3
        print(f'单排：已确认 {equipped[1]}（武器栏 {equipped[0]}），已请求换弹。')
        return inventory

    def update_hand(self, state, at=None):
        # 尚未读到过 HUD 时沿用原有背包核验；读到后不再凭旧背包记录猜手持物。
        at = time.monotonic() if at is None else at
        if state != 'reload':
            self.reload_sample = None
        if self.hand == 'inventory' and state is None:
            return
        if state is None or state != self.hand:
            self.previous = None
        # 敌人可能已经离开画面。独立确认切换完成，不因切换动画闪过一帧而重按 X。
        if (self.waiting_hands and state in ('hands', 'gun') and state == self.hand
                and self.hand_at >= self.switch_until and 0 < at-self.hand_at <= .45):
            self.waiting_hands = False
        self.hand, self.hand_at = state, at

    def _reload(self, generation):
        if self._tap('r', generation=generation):
            self.next_fire = time.monotonic() + 3
            self.shots = 0
            print('单排：确认空弹匣且有备弹，已请求换弹。')

    def reload_if_needed(self, at, stop_moving):
        """不依赖背包记录或人物框；首帧留给下一张 HUD 复核，冷却期间不阻塞导航。"""
        previous, self.reload_sample = self.reload_sample, None
        if (self.hand != 'reload' or self.hand_at != at or at < max(self.next_fire, self.switch_until)
                or self.waiting_hands or not 0 <= time.monotonic()-at <= .32
                or not self.active() or cursor_visible()):
            return False
        generation = getattr(self.bot, '_pause_generation', 0)
        self.previous = None
        stop_moving()
        with self.bot._input_lock:
            if (not self.active() or cursor_visible() or time.monotonic()-at > .32
                    or generation != getattr(self.bot, '_pause_generation', 0)):
                return True
            if previous and previous[1] == generation and 0 < at-previous[0] <= .45:
                self._reload(generation)
            else:
                self.reload_sample = (at, generation)
        return True

    def can_shoot(self):
        return bool(self.weapon and self.hand in ('inventory', 'gun') and not self.waiting_hands)

    def close_combat(self, boxes, shape, at, stop_moving, state, *, first_person=False):
        """只有当前屏幕确认手持状态和近身人物时才接管；切换动画中不点左键。"""
        prev, self.previous = self.previous, None
        generation = getattr(self.bot, '_pause_generation', 0)
        if (state not in ('hands', 'empty', 'throwable', 'reload') or not 0 <= time.monotonic()-at <= .32
                or not self.active() or cursor_visible() or at < self.switch_until):
            return False
        if state != 'hands' and (self.waiting_hands or (state == 'reload' and at < self.next_fire)):
            return False
        h, w = shape[:2]
        box = _close_target(boxes, w, h, first_person, self.observer.cue, at)
        if box is None:
            return False
        stop_moving()
        with self.bot._input_lock:
            if (not self.active() or cursor_visible() or time.monotonic()-at > .32
                    or generation != getattr(self.bot, '_pause_generation', 0)):
                return True
            mode = (state, first_person, generation)
            self.previous = (at, box, mode)
            if not prev or prev[2] != mode or not _confirmed(prev, at, box, boxes):
                return True
            if state != 'hands':
                self.previous = None
                if state == 'reload':
                    self._reload(generation)
                elif self._tap('x', generation=generation):
                    self.waiting_hands = True
                    self.switch_until = time.monotonic() + .35
                    print('单排：近敌，' + ('手持投掷物' if state == 'throwable' else '枪内和备弹均为空') + '，已按 X，等待确认空手。')
                return True
            self.waiting_hands = False
            x, y, r, b, _ = box
            dx = (x+r-w)/2
            cropped = b > .92*h
            dy = y + (.12 if cropped else .4)*(b-y) - h/2
            centered = (abs(dx) <= .42*(r-x) and abs(dy) <= .26*(b-y))
            # 贴脸只剩头肩在画面下沿，不能要求完整躯干覆盖准星。
            if first_person and cropped and y <= .72*h and x <= w/2 <= r:
                centered = True
            if not centered:
                self.previous = None
                self.bot.rotate_mouse_raw(round(max(-180, min(180, .55*dx))),
                                          round(max(-100, min(100, .55*dy))), duration=.025, sway=False)
            elif at >= self.next_punch:
                self.bot.human_click(move=False)
                if at >= self.next_punch + 1:
                    print('单排：连续确认近身人物，空手反击。')
                self.next_punch = time.monotonic() + .28
        return True

    def engage(self, boxes, shape, at, stop_moving):
        """接管本帧时返回 True；先停步，转向后必须重新取帧核验。"""
        h, w = shape[:2]
        now = time.monotonic()
        previous, self.previous = self.previous, None
        if not self.can_shoot() or not 0 <= now-at <= .32 or not self.active() or cursor_visible():
            return False
        training = self.observer.training is True
        box = _target(boxes, w, h, training=training)
        if box is None:
            return False
        stop_moving()
        self.previous = (at, box, 'gun')
        confirmed = previous and previous[2] == 'gun' and _confirmed(previous, at, box, boxes)
        x, y, r, b, confidence = box
        dx = (x+r-w)/2
        dy = y + .43*(b-y) - h/2
        centered = abs(dx) <= .28*(r-x) and abs(dy) <= .19*(b-y)
        # 靶场强候选首帧可转向，但不能开火；每次转向后仍需两张新帧。
        if not confirmed and (centered or not training or confidence < .8):
            return True
        with self.bot._input_lock:
            if not self.active() or cursor_visible() or time.monotonic()-at > .32:
                self.previous = None
                return True
            if not centered:
                self.previous = None
                gain, limit, duration = (.65, 170, .025) if training else (.45, 110, .05)
                self.bot.rotate_mouse_raw(round(max(-limit, min(limit, gain*dx))),
                                          round(max(-75, min(75, gain*dy))), duration=duration, sway=False)
            elif now >= self.next_fire:
                if self.shots >= 15:
                    self._tap('r')
                    self.shots = 0
                    self.next_fire = time.monotonic() + 3
                else:
                    # human_click 在 finally 中松开左键，不持续按住。
                    self.bot.human_click(move=False)
                    self.shots += 1
                    self.next_fire = time.monotonic() + .15
                    if self.shots == 1:
                        print(f'单排：连续确认目标且准星对准，{self.weapon[1]} 点射。')
        return True

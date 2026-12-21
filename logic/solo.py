"""单排地面流程。只消费本帧人物框，武器状态不跨局、不跨暂停。"""
import time

import cv2
import win32con
import win32gui

from core.inventory import CALIBER, read_inventory


def cursor_visible():
    return bool(win32gui.GetCursorInfo()[0] & win32con.CURSOR_SHOWING)


def _overlaps(a, b):
    x, y, r, bottom = a[:4]
    u, v, s, t = b[:4]
    intersection = max(0, min(r, s)-max(x, u)) * max(0, min(bottom, t)-max(y, v))
    return intersection >= .3 * ((r-x)*(bottom-y) + (s-u)*(t-v) - intersection)


def _target(boxes, w, h):
    candidates = [(x, y, r, b) for x, y, r, b, conf in boxes
                  if .68 <= conf <= 1 and 0 <= x < r <= w and 0 <= y < b <= h
                  and .045*h <= b-y <= .8*h and .13 <= (r-x)/(b-y) <= 1.4
                  and not (b > .84*h and .16*w < (x+r)/2 < .7*w)]
    return min(candidates, key=lambda a: (a[0]+a[2]-w)**2 + (a[1]+a[3]-h)**2, default=None)


def _same_item(before, after, item):
    # OCR 期间可能换页或物品列表重排；点击前复核该行是否还在原位。
    if after is None or before.shape != after.shape:
        return False
    region = (slice(item.y-12, item.y+12), slice(item.x-34, item.x+34))
    a, b = [cv2.cvtColor(img[region], cv2.COLOR_BGR2GRAY) for img in (before, after)]
    return min(a.std(), b.std()) > 8 and cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] >= .78


class SoloPlay:
    def __init__(self, bot, observer):
        self.bot = bot
        self.observer = observer
        self.weapon = None
        self.previous = None
        self.next_loot = self.next_fire = 0.
        self.shots = 0

    def active(self):
        return (not self.observer.stop.is_set() and self.bot._ground_input_allowed()
                and not self.bot.check_interrupt())

    def _wait(self, seconds):
        return not self.observer.stop.wait(seconds) and self.active()

    def _tap(self, key):
        with self.bot._input_lock:
            if not self.active():
                return False
            if False in self.bot.human_key_tap(key):
                self.bot.request_stop()
                raise RuntimeError(f'单排按键失败：{key}')
            return True

    def _inventory(self):
        # 每次点击后重新识别。背包已满、物品行未变化时不重复点击。
        previous_item = None
        for step in range(6):
            if not self._wait(.55 if not step else .32):
                return None
            if not cursor_visible():
                print('单排：未看到背包光标，请检查背包键位及界面。')
                return None
            frame, info = self.bot.capture_game_screen()
            inv = read_inventory(frame)
            if not self.active() or not cursor_visible():
                return None
            if not inv:
                print('单排：未读到背包标题，请检查界面布局及 Windows 中文 OCR。')
                return None
            item = inv.next_item()
            if previous_item and previous_item.name in CALIBER and not inv.equipped:
                return None
            if not item or step == 5 or item == previous_item:
                return inv.equipped
            fresh, current = self.bot.capture_game_screen()
            if not info or info != current or not _same_item(frame, fresh, item):
                return inv.equipped
            x, y = self.bot.virtual_to_real_screen(item.x, item.y, current)
            if not self.active() or not cursor_visible():
                return None
            self.bot.human_move_cursor(x, y)
            with self.bot._input_lock:
                if not self.active() or not cursor_visible():
                    return None
                self.bot.human_click(move=False, button='right')
            previous_item = item
            print(f'单排：尝试拾取 {item.name}')
        return None

    def loot(self):
        self.previous = self.weapon = None
        self.shots = 0
        if not self.active() or cursor_visible() or not self._tap('tab'):
            return
        try:
            equipped = self._inventory()
        finally:
            if self.active() and cursor_visible():
                self._tap('tab')
            self.next_loot = time.monotonic() + 6
        if not equipped:
            print('单排：未确认主武器，不开火。')
            return
        if not self._wait(.4) or cursor_visible() or not self._tap(equipped[0]):
            return
        if not self._wait(.85) or cursor_visible() or not self._tap('r'):
            return
        self.weapon = equipped
        self.next_fire = time.monotonic() + 3
        print(f'单排：已确认 {equipped[1]}（武器栏 {equipped[0]}），已请求换弹。')

    def engage(self, boxes, shape, at, stop_moving):
        """接管本帧时返回 True；先停步，转向后必须重新取帧核验。"""
        h, w = shape[:2]
        now = time.monotonic()
        previous, self.previous = self.previous, None
        if not self.weapon or not 0 <= now-at <= .32 or not self.active() or cursor_visible():
            return False
        box = _target(boxes, w, h)
        if box is None:
            return False
        stop_moving()
        self.previous = (at, box)
        if not previous or not 0 < at-previous[0] <= .45 or not _overlaps(previous[1], box):
            return True
        x, y, r, b = box
        dx = (x+r-w)/2
        dy = y + .43*(b-y) - h/2
        centered = abs(dx) <= .28*(r-x) and abs(dy) <= .19*(b-y)
        with self.bot._input_lock:
            if not self.active() or cursor_visible() or time.monotonic()-at > .32:
                self.previous = None
                return True
            if not centered:
                self.previous = None
                self.bot.rotate_mouse_raw(round(max(-110, min(110, .45*dx))),
                                          round(max(-75, min(75, .45*dy))), duration=.05, sway=False)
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

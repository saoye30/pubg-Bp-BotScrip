"""单排背包读数：所有坐标都基于 capture_game_screen 的 1920×1080 画面。"""
from dataclasses import dataclass
import re

import cv2

from core.screen_ocr import chunks_for, read_words


# 仅接受完整枪名，避免把弹匣、枪口等配件当作枪。优先能同时拿到弹药的枪。
_FAMILIES = {
    '5.56': 'M416 M16A4 SCARL AUG QBZ G36C FAMAS K2 M249 MINI14 MK12 QBU',
    '7.62': 'AKM BERYLM762 M762 ACE32 GROZA MUTANT MK47MUTANT MK47 DP28 MG3 SKS SLR MK14 KAR98K M24 MOSINNAGANT',
    '9': 'UMP UMP9 VECTOR MP5K MICROUZI UZI PP19BIZON BIZON JS9 MP9 VSS',
    '.45': 'UMP45 TOMMYGUN 汤姆逊冲锋枪 WIN94',
    '12': 'S686 S1897 S12K DBS',
}
CALIBER = {gun: ammo for ammo, names in _FAMILIES.items() for gun in names.split()}
_SUPPLIES = {'医疗箱', '急救包', '绷带', '止痛药', '能量饮料', '肾上腺素',
             'MEDKIT', 'FIRSTAIDKIT', 'BANDAGE', 'BANDAGES', 'PAINKILLER', 'ENERGYDRINK', 'ADRENALINESYRINGE'}
_NEARBY_HEADERS = {'附近', '附近物品', '周围', '周边', 'VICINITY'}


@dataclass(frozen=True)
class Item:
    name: str
    x: int
    y: int


@dataclass(frozen=True)
class Inventory:
    equipped: tuple | None   # (武器栏快捷键, 枪名)
    nearby: tuple
    weapon_conflict: bool = False  # 同一栏读到不同枪名，不能当作空手。

    def next_item(self):
        if self.equipped:
            ammo = CALIBER[self.equipped[1]]
            choice = next((i for i in self.nearby if i.name == ammo), None)
        else:
            names = {i.name for i in self.nearby}
            choice = max((i for i in self.nearby if i.name in CALIBER),
                         key=lambda i: CALIBER[i.name] in names, default=None)
        return choice or next((i for i in self.nearby if i.name in _SUPPLIES), None)


def _supply(text):
    name = re.sub(r'[X×]?\d{1,3}$', '', text)
    return name if name in _SUPPLIES else None


def _ammo(text):
    for value, pattern in (('5.56', r'5\.?56(?:MM|毫米)'), ('7.62', r'7\.?62(?:MM|毫米)'),
                           ('9', r'9(?:MM|毫米)'), ('.45', r'\.?45(?:ACP|口径)'),
                           ('12', r'12(?:GAUGE|号口径|号霰弹|号铅弹)')):
        if re.fullmatch(pattern + r'(?:子弹|弹药)?(?:[X×]?\d{1,3})?', text):
            return value
    return None


def parse_inventory(zh, en):
    """只接受附近栏标题，或同时出现的地面分组和库存标题。右侧武器栏只核验。"""
    seen_nearby = seen_ground = seen_inventory = False
    slots = {'1': set(), '2': set()}
    nearby = []
    for words in (zh, en):
        typo_y = stock_y = None
        # 饮料罐会被读成高约 40px 的「1」。拼行前去掉图标列内的大框，
        # 保留原始文字框定位，不从物品名中猜删前缀数字。
        labels = ((t, x, y, w, h) for t, x, y, w, h in words
                  if not (100 <= x and x+w <= 162 and 117 <= y < 980 and h >= 25))
        for left, top, right, bottom, text in chunks_for(labels):
            x, y = round((left+right)/2), round((top+bottom)/2)
            text = re.sub(r'[\s\-‐–_]', '', text.upper()).replace(',', '.')
            if 50 <= x < 330 and 40 <= y < 100 and text in _NEARBY_HEADERS:
                seen_nearby = True
            elif text == '咐近' and 115 <= x <= 150 and 60 <= y <= 85:
                typo_y = y
            elif 50 <= x < 330 and 90 <= y < 120 and text in ('地面', 'GROUND'):
                seen_ground = True
            elif 365 <= x < 640 and 40 <= y < 100 and text in ('库存', '物品栏', 'INVENTORY'):
                seen_inventory = True
                if text == '库存' and 385 <= x <= 420:
                    stock_y = y
            elif 40 <= x < 365 and 120 <= y < 980:
                # 仅对附近弹药纠正形近字，仍须匹配完整口径。
                ammo = text.replace('孑弹', '子弹').replace('亳米', '毫米')
                name = text if text in CALIBER else _ammo(ammo) or _supply(text)
                if name and not any(i.name == name and abs(i.y-y) < 12 for i in nearby):
                    nearby.append(Item(name, x, y))
            elif 1160 <= x < 1800 and 50 <= y < 520:
                slot = '1' if y < 280 else '2'
                gun = text if text in CALIBER else text.removeprefix(slot)
                if gun in CALIBER:
                    slots[slot].add(gun)
                else:
                    # OCR 可能把栏位、枪名和口径合成一个框。只接受与枪名完全配套的弹药后缀。
                    for name, caliber in CALIBER.items():
                        if gun.startswith(name) and _ammo(gun[len(name):]) == caliber:
                            slots[slot].add(name)
        # 开包淡入时「附近」偶尔被读成「咐近」，仅同一引擎读到对齐的「库存」才采信。
        if typo_y is not None and stock_y is not None and abs(typo_y - stock_y) <= 6:
            seen_nearby = True
    if not (seen_nearby or (seen_ground and seen_inventory)):
        return None
    weapon = next(((key, next(iter(names))) for key, names in slots.items() if len(names) == 1), None)
    return Inventory(weapon, tuple(nearby), weapon is None and any(slots.values()))


def read_inventory(frame):
    if frame is None or frame.shape[:2] != (1080, 1920):
        return None
    # 只读背包两侧，排除中间的角色、交互提示和背包内物品。
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    panel = cv2.hconcat((gray[:990, :640], gray[:990, 1150:]))
    # 悬停时弹出的浅色物品详情含同名标题，不能把它读成下一行物资。
    for x, y, w, h, area in cv2.connectedComponentsWithStats(cv2.inRange(gray[:980, :640], 184, 255))[2][1:]:
        if 180 <= w <= 430 and h >= 100 and x >= 70 and area > .55 * w * h:
            panel[y:y+h, x:x+w] = 0
    panel[155:, 370:640] = 0
    panel[530:, 640:] = 0
    words = read_words(cv2.resize(panel, None, fx=2, fy=2), restore=True)
    if words is None:
        return None

    def to_screen(rows):
        return [(t, x/2 + (510 if x >= 1280 else 0), y/2, w/2, h/2) for t, x, y, w, h in rows]
    return parse_inventory(*map(to_screen, words))

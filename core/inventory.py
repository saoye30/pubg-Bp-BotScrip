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
_HEADERS = {'附近', '附近物品', '周围', '周边', '地面', '物品栏', '库存', 'VICINITY', 'GROUND', 'INVENTORY'}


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
    """需要背包标题；左栏可点，右侧两个主武器区域只能用于核验。"""
    seen_header = False
    slots = {'1': set(), '2': set()}
    nearby = []
    for words in (zh, en):
        for left, top, right, bottom, text in chunks_for(words):
            x, y = round((left+right)/2), round((top+bottom)/2)
            text = re.sub(r'[\s\-‐–_]', '', text.upper()).replace(',', '.')
            if x < 640 and y < 150 and text in _HEADERS:
                seen_header = True
            elif 40 <= x < 365 and 120 <= y < 980:
                name = text if text in CALIBER else _ammo(text) or _supply(text)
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
    if not seen_header:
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

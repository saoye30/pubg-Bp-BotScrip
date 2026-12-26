"""F10 大厅实际组队状态，与单人、单双、单四等匹配选项无关。"""
import cv2
import numpy as np

from core.display import match_hud_template


def _plus(size):
    # 大厅头像栏和社交页的空位都是两像素宽的十字，留出四周暗底。
    icon = np.zeros((size + 8, size + 8), np.uint8)
    mid = size // 2 + 4
    icon[4:-4, mid-1:mid+1] = icon[mid-1:mid+1, 4:-4] = 255
    return icon


class PartyVision:
    SOCIAL = ('social', (1680, 1052))
    # 点按钮右半部，避免悬停时光标挡住「离开队伍」文字。
    LEAVE = ('leave', (390, 696))

    def __init__(self, load):
        self.templates = {}
        for name in ('party_social', 'party_leave', 'activity_close'):
            image = load(name + '.png')
            if image is not None and np.ptp(image):
                self.templates[name] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.small_plus = _plus(12)
        self.large_plus = _plus(22)

    def lobby_status(self, frame, info):
        """先定位社交图标，再区分三个队友位的加号与头像；缺失不能当作单人。"""
        anchor = match_hud_template(frame, info, self.templates.get('party_social'),
                                    (1615, 1025, 1705, 1080), .82)
        if not anchor:
            return None
        x, y = anchor[:2]
        empty = 0
        for offset in (147, 103, 59):
            cx = x - offset
            slot = frame[y-16:y+16, cx-16:cx+16]
            gray = cv2.cvtColor(slot, cv2.COLOR_BGR2GRAY)
            if cv2.matchTemplate(gray, self.small_plus, cv2.TM_CCOEFF_NORMED).max() >= .76:
                empty += 1
            elif gray.std() >= 14 and np.percentile(gray, 90) >= 55:
                return 'grouped'
        return 'solo' if empty == 3 else None

    def panel_status(self, frame, info):
        """社交页须同时出现退队文字和 ESC 关闭。禁用按钮也能匹配，需另查亮度。"""
        label = match_hud_template(frame, info, self.templates.get('party_leave'),
                                   (210, 665, 355, 730), .78)
        if not label or not match_hud_template(frame, info, self.templates.get('activity_close'),
                                               (0, 980, 300, 1080), .80):
            return None
        x, y, w, h = label
        brightness = np.percentile(frame[y-h//2:y+h//2, x-w//2:x+w//2], 95)
        if brightness >= 165:
            return 'grouped'
        if brightness <= 120 and all(
                match_hud_template(frame, info, self.large_plus, (240, cy-22, 296, cy+22), .75)
                for cy in (477, 553, 629)):
            return 'solo'
        return None

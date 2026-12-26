"""训练岛和正式地图共用的玩家图标识别。"""
import cv2


def _ring_and_disk(band, disk):
    """上方队号环应两侧有黄边、中间留空，下方圆点应中心实心、上下收窄。"""
    w = band.shape[1]
    left, right = round(.34 * w), round(.66 * w)
    if (band[:, :left].mean() < .14 or band[:, right:].mean() < .14
            or band[:, left:right].mean() > .28):
        return False
    d = disk.shape[1]
    left, right = round(.34 * d), round(.66 * d)
    return (.60 <= disk.mean() <= .90 and disk[left:right, left:right].mean() >= .65
            and disk[:d//5].mean() <= .80 and disk[-(d//5):].mean() <= .79)


def _numbered_player(mask, x, y, w, h):
    """只返回实心玩家圆点中心，不取含队号的整块质心。"""
    if not 1.22 * w <= h <= 2.18 * w:
        return None
    component = mask[y:y+h, x:x+w]
    band = component[round(.15 * w):round(.45 * w)]
    if _ring_and_disk(band != 0, component[-w:] != 0):
        return x + (w - 1) / 2, y + h - (w + 1) / 2

    # 队号环可能斜贴在圆点左上或右上，整块宽度不再是圆点直径。
    # 下半部不含队号，先用它定位圆盘，再在上方独立量取两侧弧线。
    dx, _, d, _ = cv2.boundingRect(component[-round(.65 * w):])
    if not max(10, .72 * w) <= d <= w or not 1.4 * d <= h <= 2.18 * d:
        return None
    cx = x + dx + (d - 1) / 2
    # 白色数字可能切断一侧黄边，需在原掩码中包含脱离连通域的短弧。
    left = max(0, x - d // 3)
    band = mask[y+round(.18*d):y+round(.5*d), left:x+w+d//3]
    rx, _, rw, _ = cv2.boundingRect(band)
    if not .60 * d <= rw <= 1.1 * d or abs(left + rx + (rw - 1) / 2 - cx) > .45 * d:
        return None
    if _ring_and_disk(band[:, rx:rx+rw] != 0, component[-d:, dx:dx+d] != 0):
        return cx, y + h - (d + 1) / 2


def _split_player(mask, x, y, w, h):
    """黄标压住圆盘上部时，仅在实心下半块正上方尝试接回一两行断口。"""
    top = y + h - w
    if top < 0:
        return None
    disk = mask[top:y+h, x:x+w]
    # 必须有独立的上弧，不能把孤立的扁色块当成圆盘。
    if cv2.countNonZero(disk[:w-h-1]) < .5 * w:
        return None
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    joined = cv2.morphologyEx(disk, cv2.MORPH_CLOSE, kernel) != 0
    edge = w // 5
    if (joined[w-h-1].mean() < .35 or not .60 <= joined.mean() <= .90
            or joined[w//3:2*w//3, w//3:2*w//3].mean() < .75
            or joined[:edge].mean() > .80 or joined[-edge:].mean() > .80):
        return None
    return x + (w - 1) / 2, top + (w - 1) / 2


def player_candidates(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (21, 135, 135), (36, 255, 255))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    players = []
    for (x, y, w, h, area), center in zip(stats[1:], centers[1:]):
        if 10 <= w <= 32 and 10 <= h <= 32 and .78 <= w / h <= 1.25 and .58 <= area / (w * h) <= .93:
            # 粗边空心图钉的整体填充率也可能达标，仍要核实中心是实心的。
            core = mask[y+h//3:y+h-h//3, x+w//3:x+w-w//3]
            if (core != 0).mean() >= .60:
                players.append(tuple(center))
        elif 12 <= w <= 32 and 1.25 < w / h <= 1.6 and .60 <= area / (w * h) <= .93:
            point = _split_player(mask, int(x), int(y), int(w), int(h))
            if point is not None:
                players.append(point)
        elif 12 <= w <= 32 and h > w:
            point = _numbered_player(mask, int(x), int(y), int(w), int(h))
            if point is not None:
                players.append(point)
    return players


def player_position(image):
    players = player_candidates(image)
    return players[0] if len(players) == 1 else None

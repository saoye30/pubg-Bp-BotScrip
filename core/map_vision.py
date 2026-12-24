"""训练岛和正式地图共用的玩家图标识别。"""
import cv2


def _numbered_player(component):
    """上方空心队号贴住下方实心玩家圆点。只返回圆点中心，不取整块质心。"""
    h, w = component.shape
    if not (12 <= w <= 32 and 1.22 * w <= h <= 2.18 * w):
        return None
    # 实心圆直径接近图标宽度。队号环左右都有黄边，中心为暗底白字。
    band = component[round(.15 * w):round(.45 * w)]
    left, right = round(.34 * w), round(.66 * w)
    if (band[:, :left].mean() < .14 or band[:, right:].mean() < .14
            or band[:, left:right].mean() > .28):
        return None
    disk = component[-w:]
    if not .60 <= disk.mean() <= .90 or disk[left:right, left:right].mean() < .65:
        return None
    # 排除黄标水滴、上下两个空心环和底部方块。
    if disk[:w//5].mean() > .80 or disk[-(w//5):].mean() > .79:
        return None
    return (w - 1) / 2, h - (w + 1) / 2


def player_candidates(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (21, 135, 135), (36, 255, 255))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    players = []
    for (x, y, w, h, area), center in zip(stats[1:], centers[1:]):
        if 10 <= w <= 32 and 10 <= h <= 32 and .78 <= w / h <= 1.25 and .58 <= area / (w * h) <= .93:
            players.append(tuple(center))
        elif 12 <= w <= 32 and h > w:
            # 队号环右半边常被白色数字切断；用原始框校验两侧弧线及下方圆盘。
            point = _numbered_player(mask[y:y+h, x:x+w] != 0)
            if point is not None:
                players.append((float(x + point[0]), float(y + point[1])))
    return players


def player_position(image):
    players = player_candidates(image)
    return players[0] if len(players) == 1 else None

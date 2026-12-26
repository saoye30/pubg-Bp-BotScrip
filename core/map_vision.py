"""训练岛和正式地图共用的玩家图标识别。"""
import cv2
import numpy as np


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


def _dark_yellow(seam):
    return cv2.inRange(seam, (21, 135, 85), (36, 255, 134)) != 0


def _disk_mask(d, radius=None):
    offset = (d - 1) / 2
    yy, xx = np.ogrid[:d, :d]
    radius = d / 2 if radius is None else radius
    return (xx - offset)**2 + (yy - offset)**2 <= radius**2


def _split_player(mask, hsv, x, y, w, h):
    """黄标压住圆盘上部时，仅在实心下半块正上方尝试接回一两行断口。"""
    top = y + h - w
    if top < 0:
        return None
    disk = mask[top:y+h, x:x+w]
    # 必须有独立的上弧，不能把孤立的扁色块当成圆盘。
    if cv2.countNonZero(disk[:w-h-1]) < .5 * w:
        return None
    if w / h > 1.6:
        # 断口靠近圆心时，下半块可能仅有 18×10。闭合前核实两行暗黄，
        # 上下两块还须分别吻合圆形，避免跨地图底色拼接相邻色块。
        dark = _dark_yellow(hsv[y-2:y, x:x+w])
        if dark.mean(axis=1).min() < .80:
            return None
        match = (disk != 0) == _disk_mask(w)
        if match[:w-h-2].mean() < .90 or match[-h:].mean() < .90:
            return None
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    joined = cv2.morphologyEx(disk, cv2.MORPH_CLOSE, kernel) != 0
    edge = w // 5
    if (joined[w-h-1].mean() < .35 or not .60 <= joined.mean() <= .90
            or joined[w//3:2*w//3, w//3:2*w//3].mean() < .75
            or joined[:edge].mean() > .80 or joined[-edge:].mean() > .80):
        return None
    return x + (w - 1) / 2, top + (w - 1) / 2


def _side_split_player(mask, hsv, x, y, w, h):
    """黄标下的圆盘被竖向暗线切断。只在主体一侧找窄弧，不闭合整图。"""
    pad = h // 2
    start = max(0, x - pad)
    middle = mask[y+h//3:y+h-h//3, start:x+w+pad]
    dx, _, d, _ = cv2.boundingRect(middle)
    left = start + dx
    top = y + h - d
    if not .90 * h <= d <= 1.1 * h or top < round(.7 * d):
        return None
    if left == x:
        step = -1
    elif left + d == x + w:
        step = 1
    else:  # 两侧都有额外黄块，无法确定哪一块属于玩家。
        return None

    # 将窄弧统一放到左边。断口本身仍须是暗黄色，不能跨过地图底色拼接黄块。
    side = middle[:, dx:dx+d][:, ::step][:, :d-w]
    _, _, arc, _ = cv2.boundingRect(side)
    if arc < 2 or not 1 <= d - w - arc <= 2 or (side[:, :arc] != 0).mean() < .65:
        return None
    disk = mask[top:y+h, left:left+d][:, ::step] != 0
    seam = hsv[top:y+h, left:left+d][:, ::step][:, arc:d-w]
    dark = _dark_yellow(seam)
    if dark[d//3:d-d//3].mean() < .8:
        return None
    disk[:, arc:d-w] |= dark

    # 必须同时有上方空心环和下方完整圆形；位置只取圆盘中心。
    cap = mask[top-round(.7*d):top-round(.4*d), left+d//3:left+d-d//3]
    if cv2.countNonZero(cap) < .25 * d:
        return None
    band = mask[top-round(.4*d):top-round(.1*d), left:left+d]
    rx, _, rw, _ = cv2.boundingRect(band)
    if rw < .65 * d or not _ring_and_disk(band[:, rx:rx+rw] != 0, disk):
        return None
    offset = (d - 1) / 2
    if (_disk_mask(d) == disk).mean() >= .90:
        return left + offset, top + offset


def _edge_seam(seam, bright, expected):
    """偏心断口须有一两行连续暗黄，且两侧都能看到亮黄圆弧。"""
    for dark, body, disk in ((seam, bright, expected), (seam.T, bright.T, expected.T)):
        rows = np.flatnonzero((dark & disk).sum(axis=1) >= .8 * disk.sum(axis=1))
        if not 1 <= len(rows) <= 2 or rows[-1] - rows[0] > 1:
            continue
        first, last = rows[0], rows[-1]
        if first < 2 or last >= len(disk)-2:
            continue
        if all(body[i, disk[i]].mean() >= .65 for i in (first-1, last+1)):
            return True
    return False


def _fits_disk(raw, bright, joined, colors, pieces):
    """四个象限都要有亮黄色实体，不能只靠补缝造出圆心或缺失的一角。"""
    d = len(raw)
    sides = (slice(0, d//2), slice(d-d//2, d))
    if any(bright[y, x].mean() < .22 for y in sides for x in sides):
        return False
    middle = np.s_[d//3:d-d//3, d//3:d-d//3]
    seam = raw & ~bright
    expected = _disk_mask(d, d//2)
    if seam.any():
        if not seam[middle].any():
            # 下沿被切下时圆心仍然明亮，暗孔不能用偏心断口来解释。
            if (not _edge_seam(seam, bright, expected)
                    or np.any((~raw[middle]) & (colors[middle][:, :, 2] < 135))):
                return False
        # 允许圆心的小白点，不能把整行地图底色或图钉内孔当作压暗的黄线。
        _, _, w, h = cv2.boundingRect((~raw[middle]).astype(np.uint8))
        # 压缩暗边只佐证盘内缺口，不能向外扩张圆盘。叠在上方的图钉可遮住一小段上弧。
        missing = expected & ~raw
        mismatch = missing | (bright & ~expected)
        return (w*h <= 8 and max(w, h) <= 4 and missing.sum() <= max(4, .08*expected.sum())
                and mismatch.mean() <= .12 and mismatch[d//2:].mean() <= .12
                and all(mismatch[y, x].mean() < .19 for y in sides for x in sides))
    if not joined[middle].all():
        return False
    if pieces >= 4:
        # 不透明十字线可能恰好切掉奇数直径的四个轴端像素。
        return (joined == _disk_mask(d, (d+1)//2)).mean() >= .94
    # 没有暗黄色支撑的单条切线：要求高反差黑/白细线贯穿中心，且两半互补。
    gap = joined & ~bright
    _, _, w, h = cv2.boundingRect(gap.astype(np.uint8))
    if min(w, h) not in (1, 2) or max(w, h) < .75*d or not gap[middle].any():
        return False
    ink = colors[gap]
    return ((ink[:, 2].max() <= 55 or (ink[:, 1].max() <= 45 and ink[:, 2].min() >= 190))
            and (joined == expected).mean() >= .97)


def _disk_bounds(shape, yellow):
    mask = shape.astype(np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 12:
        return None
    # 切线可能盖掉奇数直径的两个轴端像素。
    if abs(w-h) == 2 and max(w, h) % 2 and max(w, h) <= 32:
        d = max(w, h)
        x -= (d-w)//2
        y -= (d-h)//2
        if x >= 0 and y >= 0 and x+d <= mask.shape[1] and y+d <= mask.shape[0]:
            return x, y, d
        return None
    # 顶端可能贴着图钉或队号环，只用下方圆盘决定直径和圆心。
    dx, _, d, _ = cv2.boundingRect(mask[y+h-round(.60*w):y+h, x:x+w])
    if not 12 <= d <= 32 or h > 2.2*d:
        return None
    # 最上沿可能整行被压暗；必须在原图中找到对应的暗黄弧，裁出画面的不补。
    if d > h and (d != h+1 or y == 0 or cv2.countNonZero(yellow[y-1:y, x+dx:x+dx+d]) < d//5):
        return None
    return x+dx, y+h-d, d


def _fragmented_disks(hsv, labels, stats):
    """先在碎片附近还原轮廓，再按整个圆盘定位；不按碎片数量或质心投票。"""
    # 只从有面积的亮黄块出发。按原连通域编号去重，不把相邻图标一起膨胀。
    seen = set()
    for index, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if (index in seen or min(w, h) < 4 or max(w, h) > 32 or area < 12
                or area < .35*w*h):
            continue
        left, top = max(0, x-32), max(0, y-32)
        roi = np.s_[top:y+h+32, left:x+w+32]
        ids = labels[roi]
        if not np.any((ids != 0) & (ids != index)):
            continue
        # 允许压暗的黄线穿过圆心。细十字会同时切掉横纵直径，要先接回两轴。
        yellow = cv2.inRange(hsv[roi], (21, 135, 85), (36, 255, 255))
        joined = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        sx = x-left + int(np.argmax(ids[y-top, x-left:x-left+w] == index))
        _, _, width, height = cv2.floodFill(joined, None, (sx, y-top), 1, flags=8)[3]
        if not (12 <= width <= 48 and 12 <= height <= 74):
            continue
        group = joined == 1
        # 先用亮黄主体量直径，忽略脱落的小点；轴端也被切断时再核对带暗线的轮廓。
        body = group & (ids != 0) & (stats[ids, cv2.CC_STAT_AREA] >= 12)
        for shape in (body, group):
            bounds = _disk_bounds(shape, yellow)
            if bounds is None:
                continue
            x0, y0, d = bounds
            region = np.s_[y0:y0+d, x0:x0+d]
            disk = group[region]
            parts, sizes = np.unique(ids[region][disk], return_counts=True)
            pieces = set(parts[(parts != 0) & (sizes >= .04*d*d)])
            if len(pieces) < 2 or index not in pieces or not seen.isdisjoint(pieces):
                continue
            bright = (ids[region] != 0) & disk
            if _fits_disk(yellow[region] != 0, bright, disk, hsv[roi][region], len(pieces)):
                seen.update(pieces)
                r = (d-1)/2
                yield (left+x0+r, top+y0+r), pieces
                break


def player_candidates(image):
    """返回自身图标的可能圆心，数量不是玩家人数；先合并碎片，后检查独立轮廓。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (21, 135, 135), (36, 255, 255))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    players = []
    merged = set()
    if count > 2:
        for center, pieces in _fragmented_disks(hsv, labels, stats):
            players.append(center)
            merged.update(pieces)
    for index, ((x, y, w, h, area), center) in enumerate(zip(stats[1:], centers[1:]), 1):
        if index in merged:
            continue
        if 10 <= w <= 32 and 10 <= h <= 32 and .78 <= w / h <= 1.25 and .58 <= area / (w * h) <= .93:
            # 粗边空心图钉的整体填充率也可能达标，仍要核实中心是实心的。
            core = mask[y+h//3:y+h-h//3, x+w//3:x+w-w//3]
            if (core != 0).mean() >= .60:
                players.append(tuple(center))
        elif 12 <= w <= 32 and 1.25 < w / h <= 1.85 and .60 <= area / (w * h) <= .93:
            point = _split_player(mask, hsv, int(x), int(y), int(w), int(h))
            if point is not None:
                players.append(point)
        elif 12 <= w <= 32 and h > w:
            point = _numbered_player(mask, int(x), int(y), int(w), int(h))
            if point is None and h <= 32 and .60 <= w / h < .78 and area >= .68 * w * h:
                point = _side_split_player(mask, hsv, int(x), int(y), int(w), int(h))
            if point is not None:
                players.append(point)
    return players


def player_position(image):
    players = player_candidates(image)
    return players[0] if len(players) == 1 else None

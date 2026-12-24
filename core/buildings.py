"""本地外墙参考图补充两类检测器；以几何一致的特征定位，不能据此发送交互键。"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


def indoors(frame):
    # 不使用右下角小地图；朝向敞开的门时允许局部可见天空和草地。
    small = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
    region = small[26:237, 21:338]
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    floor = gray[-55:]
    edges = cv2.Canny(gray, 30, 75)
    if (gray.std() < 10 or gray[:56].mean() > 155 or edges[-55:].mean() > 39
            or floor.std() > 43 or not 6 < edges.mean() < 48):
        return False
    sky = cv2.inRange(cv2.cvtColor(region[:60], cv2.COLOR_BGR2HSV), (89, 34, 135), (125, 255, 255))
    if sky.mean() > 45:
        return False
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 22, minLineLength=38, maxLineGap=6)
    if lines is None:
        return False
    uprights = set()
    seam = False
    for x, y, r, b in lines[:, 0]:
        dx, dy = abs(r-x), abs(b-y)
        if dy > 45 and dx < .22 * dy:
            uprights.add(x // 24)
        if dx > 48 and dy < .55 * dx and max(y, b) > 103:
            seam = True
    return len(uprights) >= 2 and seam


# 只有确实看见底层入口的参考面才标注门，坐标相对于外墙裁剪框。
_FACES = {'front': (.362, .83, .096, .26), 'rear': (.51, .81, .092, .28),
          'cabin': (.345, .645, .085, .55), 'side': None, 'shed': None, 'mansion': None}


@lru_cache(maxsize=1)
def _references():
    refs = []
    for name, door in _FACES.items():
        path = Path(__file__).resolve().parents[1] / 'image' / 'facades' / (name + '.png')
        if not path.is_file():
            continue
        gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        key, desc = _features(gray)
        if desc is not None:
            refs.append((name, door, gray, key, desc))
    return refs


def _features(gray):
    detector = cv2.SIFT_create(nfeatures=1600, contrastThreshold=.018)
    key, desc = detector.detectAndCompute(gray, None)
    return np.float32([k.pt for k in key]), desc


def facade(frame):
    """返回当前帧的外墙和可见一层门候选；不把侧窗、二楼门当作入口。"""
    h, w = frame.shape[:2]
    factor = 960 / w
    gray = cv2.cvtColor(cv2.resize(frame, (960, round(h*factor)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gray[:round(.09*len(gray))] = 0
    gray[round(.55*len(gray)):, 714:] = 0
    if gray.std() < 6:
        return None
    points, features = _features(gray)
    if features is None or len(features) < 10:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    best, result = 0, None
    for name, door, reference, keys, desc in _references():
        rh, rw = reference.shape
        pairs = [a for a, b in matcher.knnMatch(desc, features, k=2) if a.distance < .78*b.distance]
        if len(pairs) < 8:
            continue
        src = keys[[m.queryIdx for m in pairs]]
        dst = points[[m.trainIdx for m in pairs]]
        mat, good = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=3)
        if mat is None or good.sum() < max(8, .43*len(pairs)) or good.sum() <= best:
            continue
        spread = np.ptp(src[good.ravel() != 0], axis=0)
        if (spread[0] < .25*rw or not .33 < mat[0, 0] < 3.5
                or abs(mat[0, 1]) > .21 * mat[0, 0]):
            continue

        if spread[1] < .22*rh:
            # 侧墙的特征可能集中在同一排窗框；此时必须对齐后复核整面墙。
            if door or spread[0] < .55*rw:
                continue
            aligned = cv2.warpAffine(gray, mat, (rw, rh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            if cv2.matchTemplate(aligned, reference, cv2.TM_CCOEFF_NORMED)[0, 0] < .75:
                continue

        def project(x, y, width, height):
            cx, cy = mat @ (x*rw, y*rh, 1) / factor
            return dict(x=float(cx), y=float(cy), w=width*rw*mat[0, 0]/factor,
                        h=height*rh*mat[0, 0]/factor, facade=name)

        wall = project(.5, .5, 1., 1.)
        opening = project(*door) if door else None
        if opening and not (.04*w < opening['x'] < .96*w and .26*h < opening['y'] < .92*h):
            opening = None
        best, result = int(good.sum()), (wall, opening)
    if result is not None:
        return result
    # 降采样后素色侧墙只剩少量窗框特征。用多尺度墙面相关性复核，不推断门。
    small = cv2.resize(gray, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    for name, door, reference, _, _ in _references():
        if name != 'side':
            continue
        for scale in (.45, .4, .5, .35, .55, .3, .6):
            patch = cv2.resize(reference, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            ph, pw = patch.shape
            if ph > len(small) or pw > small.shape[1]:
                continue
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(small, patch, cv2.TM_CCOEFF_NORMED))
            if score >= .82:
                return dict(x=(2*x+pw)/factor, y=(2*y+ph)/factor, w=2*pw/factor,
                            h=2*ph/factor, facade=name), None
    return None

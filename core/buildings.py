"""本地外墙参考图补充两类检测器；以几何一致的特征定位，不能据此发送交互键。"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


def indoors(frame):
    """仅在有分散的室内纵深证据时通过；不使用右下小地图。"""
    small = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
    region = small[25:241, 10:350]
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 30, 75)
    # 允许窗外局部亮光和带木纹的地板，但排除大片亮天空、草地和密集地图。
    if (gray.std() < 10 or (gray[:60] > 140).mean() > .25 or gray[-60:].std() > 43
            or edges[-60:].mean() > 66 or not 8 < edges.mean() < 52):
        return False
    sky = cv2.inRange(cv2.cvtColor(region[:60], cv2.COLOR_BGR2HSV), (89, 34, 135), (125, 255, 255))
    if sky.mean() > 45:
        return False
    # 背包的背景模糊、地图的纹理过密。至少四分之一的分区清晰，不能只看局部文字。
    detail = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    blocks = cv2.resize(detail, (5, 4), interpolation=cv2.INTER_AREA)
    if (blocks > 6).sum() < 5 or np.median(blocks) > 20:
        return False

    # 先轻度平滑，防止门框被背景窗格和地板的交叉细线切成短段。
    lines = cv2.createLineSegmentDetector().detect(cv2.GaussianBlur(gray, (3, 3), .7))[0]
    if lines is None:
        return False
    x, y, r, b = lines[:, 0].T
    dx, dy = np.abs(r-x), np.abs(b-y)
    vertical = x[(dy > 4*dx) & (dy > 20)]
    # 近处贯穿视野的门框后面即便能看到房间，也不能据此确认已经跨过门槛。
    if len(vertical) < 2 or np.ptp(vertical) < 40:
        return False
    if np.any(dy > .95*len(gray)) or ((dy > 125) & (dx < .08*dy)).sum() >= 4:
        return False
    # 门板、窗格和检测框也有横竖线。下半部必须有横向分散的透视线；
    # 接近水平的浅斜线需要多条相互印证，不能只凭一条横档或台阶。
    sloped = (dy > .045*dx) & (dy < 2.8*dx) & (np.hypot(dx, dy) > 19)
    lower = sloped & ((y+b) > 200)
    if sloped.sum() < 4 or lower.sum() < 2 or np.ptp((x[lower]+r[lower]) / 2) < 55:
        return False
    return bool(lower.sum() >= 5 or np.any(lower & (dy > .11*dx)))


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


def _wall_match(gray, reference, keys, points, matches, *, sparse):
    """稀疏匹配仅用来找墙，必须在可见区域复核整面结构。"""
    rh, rw = reference.shape
    ratio = .85 if sparse else .78
    pairs = [a for a, b in matches if a.distance < ratio*b.distance]
    minimum = 5 if sparse else max(8, .43*len(pairs))
    if len(pairs) < minimum:
        return None
    src = keys[[m.queryIdx for m in pairs]]
    dst = points[[m.trainIdx for m in pairs]]
    mat, good = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=4 if sparse else 3)
    if (mat is None or good.sum() < minimum or not .33 < mat[0, 0] < (5 if sparse else 3.5)
            or abs(mat[0, 1]) > .21 * mat[0, 0]):
        return None
    inliers = good.ravel() != 0
    sx, sy = np.ptp(src[inliers], axis=0)
    if sx < .25*rw or len(np.unique(dst[inliers], axis=0)) < 5:
        return None
    aligned = cv2.warpAffine(gray, mat, (rw, rh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    if sparse:
        # 近距离时墙面可部分出画，不能把出画和小地图遮罩的黑边也拿去匹配。
        visible = aligned != 0
        if sy < .12*rh or visible.mean() < .35:
            return None
        score = cv2.matchTemplate(aligned[visible], reference[visible], cv2.TM_CCOEFF_NORMED)
        if score[0, 0] < .35:
            return None
    elif sy < .22*rh:
        # 同一排窗框只能确认墙面，不能推出门的位置。
        if sx < .55*rw or cv2.matchTemplate(aligned, reference, cv2.TM_CCOEFF_NORMED)[0, 0] < .75:
            return None
    return mat, int(good.sum()), aligned if not sparse and sy >= .22*rh else None


def _door_visible(aligned, reference, door):
    # 参考面投影不是可见性证据；门被遮挡、出画或与参考不符时只报墙。
    x, y, w, h = door
    rh, rw = reference.shape
    area = np.s_[round((y-h/2)*rh):round((y+h/2)*rh), round((x-w/2)*rw):round((x+w/2)*rw)]
    patch = aligned[area]
    return (np.count_nonzero(patch) > .95*patch.size
            and cv2.matchTemplate(patch, reference[area], cv2.TM_CCOEFF_NORMED)[0, 0] >= .55)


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
    best, result = (False, 0), None
    for name, door, reference, keys, desc in _references():
        rh, rw = reference.shape
        matches = matcher.knnMatch(desc, features, k=2)
        found = _wall_match(gray, reference, keys, points, matches, sparse=False)
        strong = found is not None
        if not strong and not best[0]:
            found = _wall_match(gray, reference, keys, points, matches, sparse=True)
        if found is None:
            continue
        mat, count, aligned = found
        if (strong, count) <= best:
            continue

        def project(x, y, width, height):
            cx, cy = mat @ (x*rw, y*rh, 1) / factor
            return dict(x=float(cx), y=float(cy), w=width*rw*mat[0, 0]/factor,
                        h=height*rh*mat[0, 0]/factor, facade=name)

        wall = project(.5, .5, 1., 1.)
        opening = None
        if door and aligned is not None and _door_visible(aligned, reference, door):
            opening = project(*door)
        if opening and not (.04*w < opening['x'] < .96*w and .26*h < opening['y'] < .92*h):
            opening = None
        best, result = (strong, count), (wall, opening)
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

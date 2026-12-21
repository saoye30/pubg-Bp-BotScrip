# -*- coding: utf-8 -*-
"""跑毒/安全区进入策略（按原版 ops.circle + flow.phases._phase_circle_safe_zone_loop 复刻）。

复刻的是"决策层"：
- 从大地图截图里找安全区白圈（RANSAC 圆拟合）和玩家黄点（最大黄块质心）；
- 判定玩家在圈内/圈外；
- 按「进圈方式 / 进圈标点」算出进圈终点（毒圈边 0.85R / 毒圈中点 0.3R；反跑用 1.6R）；
- 阶段与暂停规则：原地等死不跑，持续进圈随时跑，N 阶段反跑只在对应阶段反跑。
坐标一律使用原版 1920×1080 虚拟客户区坐标系；识别只在地图 ROI（424,0,1080,1080）内进行。
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from core.strategy import (CIRCLE_ENTRY_MODE_TO_REVERSE_PHASES, CIRCLE_TARGET_MODE_OPTIONS,
                           normalize_circle_entry_mode, normalize_circle_target_mode)

# 原版默认值
MAP_ROI = (424, 0, 1080, 1080)          # 大地图渲染区域 x, y, w, h
WHITE_RGB_LO, WHITE_RGB_HI = 222, 254   # 白圈像素范围（排除纯白 255 的文字）
BLUE_HSV_LOWER = (95, 60, 30)           # 地图蓝色示意区
BLUE_HSV_UPPER = (135, 255, 255)
YELLOW_HSV_LOWER = (18, 80, 120)
YELLOW_HSV_UPPER = (40, 255, 255)
MIN_RADIUS, MAX_RADIUS = 2, 540
TARGET_RADIUS_RATIO = 0.85              # 毒圈边
CENTER_TARGET_RADIUS_RATIO = 0.3        # 毒圈中点
REVERSE_TARGET_RADIUS_RATIO = 1.6       # 反跑目标
CENTER_TARGET_CANDIDATE_RINGS = 3
CENTER_TARGET_CANDIDATE_ANGLES = 12
OUTSIDE_CONFIRM = 2                     # 连续两帧圈外才动
INSIDE_MARGIN = 0.0
SMALL_INITIAL_CONFIRM_RADIUS = 40.0
PHASE_ROI = (1810, 740, 1905, 790)      # 小地图「阶段 N」文字区域


@dataclass(frozen=True)
class Circle:
    cx: float
    cy: float
    r: float

    def contains(self, point, margin=0.0):
        return math.hypot(point[0] - self.cx, point[1] - self.cy) <= self.r + margin


@dataclass(frozen=True)
class CircleDecision:
    action: str            # 'wait' 继续等 / 'run' 进圈 / 'die' 原地等死
    target: tuple | None   # 目标点（虚拟客户区坐标）
    reason: str


def find_safe_zone_circle(frame, roi=MAP_ROI, *, white_lo=WHITE_RGB_LO, white_hi=WHITE_RGB_HI,
                          min_radius=MIN_RADIUS, max_radius=MAX_RADIUS):
    """用白圈像素 + RANSAC 圆拟合找安全区；失败返回 None。

    frame: 1920×1080 BGR（虚拟客户区）；roi: (x, y, w, h)。
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    x, y, w, h = (int(v) for v in roi)
    x, y = max(0, x), max(0, y)
    patch = frame[y:y + h, x:x + w]
    if patch.size == 0:
        return None
    rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
    mask = cv2.inRange(rgb, (white_lo, white_lo, white_lo), (white_hi, white_hi, white_hi))
    # 去掉成片的白字/白色 UI：白圈是细线，面积过大的连通块直接忽略
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    thin = np.zeros_like(mask)
    for idx in range(1, count):
        area = stats[idx, cv2.CC_STAT_AREA]
        width = stats[idx, cv2.CC_STAT_WIDTH]
        height = stats[idx, cv2.CC_STAT_HEIGHT]
        if area < 12:
            continue
        extent = max(width, height)
        # 白圈是一整条空心圆环：外接框很大、面积占比低（空心），不能按实心块删除。
        # 只去掉又大又实心的白字/白底 UI 块。
        fill = area / max(1, width * height)
        if fill > 0.55 and extent > 60:
            continue
        if extent > 60 and fill < 0.45:
            # 空心大环：只保留边缘 3px 左右，避免整圈像素把 RANSAC 拖慢
            thin[labels == idx] = 255
        else:
            thin[labels == idx] = 255
    points = np.column_stack(np.where(thin > 0))          # (row=y, col=x)
    if len(points) < 40:
        return None
    if len(points) > 6000:
        # 等距抽稀，保留整圈形状
        step = max(1, len(points) // 6000)
        points = points[::step]
    return _ransac_circle(points, min_radius, max_radius, (x, y))


def _fit_circle_3(p1, p2, p3):
    ax, ay = p1
    bx, by = p2
    cx, cy = p3
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-6:
        return None
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    return ux, uy, r


def _ransac_circle(points, min_radius, max_radius, offset=(0, 0), *, iterations=400, tolerance=3.0, seed=7):
    """对白圈点集做圆拟合；返回 Circle（虚拟客户区坐标）或 None。

    纯随机三点取样在整圈点密度不均时命中率低：先按角度分桶取代表性点，
    每个桶内随机取点，保证三个样本落在圆周不同位置。
    """
    n = len(points)
    rng = np.random.default_rng(seed)
    ys = points[:, 0].astype(float)
    xs = points[:, 1].astype(float)
    best = None
    best_inliers = 0
    coords = np.column_stack((xs, ys))
    # 用外接圆心（均值）分 48 个角度桶，每桶内随机取点，保证三点分布分散
    mx, my = xs.mean(), ys.mean()
    angles = np.arctan2(ys - my, xs - mx)
    bins = ((angles + math.pi) / (2 * math.pi) * 48).astype(int) % 48
    buckets = [np.flatnonzero(bins == b) for b in range(48)]
    buckets = [b for b in buckets if len(b)]
    for _ in range(iterations * 2):
        if len(buckets) >= 3:
            pick_bins = rng.choice(len(buckets), size=3, replace=False)
            i, j, k = (int(buckets[b][rng.integers(len(buckets[b]))]) for b in pick_bins)
        else:
            i, j, k = (int(v) for v in rng.integers(0, n, size=3))
        fit = _fit_circle_3(tuple(coords[i]), tuple(coords[j]), tuple(coords[k]))
        if fit is None:
            continue
        cx, cy, r = fit
        if not (min_radius <= r <= max_radius):
            continue
        dist = np.abs(np.hypot(xs - cx, ys - cy) - r)
        inliers = int((dist <= tolerance).sum())
        if inliers > best_inliers:
            best_inliers = inliers
            best = (cx, cy, r)
    if best is None or best_inliers < max(20, n * 0.12):
        return None
    # 最小二乘精修（只用内点）
    cx, cy, r = best
    for _ in range(3):
        dist = np.abs(np.hypot(xs - cx, ys - cy) - r)
        mask = dist <= tolerance * 1.5
        if mask.sum() < 10:
            break
        A = np.column_stack((xs[mask], ys[mask], np.ones(int(mask.sum()))))
        b = xs[mask] ** 2 + ys[mask] ** 2
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy = sol[0] / 2.0, sol[1] / 2.0
        r = math.sqrt(max(1.0, sol[2] + cx * cx + cy * cy))
    ox, oy = offset
    return Circle(cx + ox, cy + oy, r)


def find_player_centroid(frame, roi=MAP_ROI, *, hsv_lo=YELLOW_HSV_LOWER, hsv_hi=YELLOW_HSV_UPPER,
                         min_area=6, max_area=4000):
    """地图上玩家黄点：最大黄色连通块质心（虚拟客户区坐标），失败返回 None。"""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    x, y, w, h = (int(v) for v in roi)
    patch = frame[y:y + h, x:x + w]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, hsv_lo, hsv_hi)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = None
    for idx in range(1, count):
        area = stats[idx, cv2.CC_STAT_AREA]
        if not (min_area <= area <= max_area):
            continue
        if best is None or area > best[0]:
            best = (area, centroids[idx][0], centroids[idx][1])
    if best is None:
        return None
    return (float(best[1]) + x, float(best[2]) + y)


def entry_target_point(circle: Circle, mode_label, target_mode_label='毒圈边'):
    """按进圈方式与标点生成目标点。

    - 原地等死 / 无效：返回 None
    - 持续进圈 / 反跑：目标点 = 圆心到玩家方向的半径比例点（毒圈边 0.85R；中点 0.3R 环上取 12 个候选）
    - 反跑（反跑阶段用 1.6R）；持续进圈用 0.85R/0.3R
    这里只做几何：返回一个 [(x, y), ...] 候选列表（原版中点会给出多环多角度候选）。
    """
    normalized = normalize_circle_entry_mode(mode_label)
    if normalized is None:
        return []
    if normalized == '原地等死':
        return []
    target = normalize_circle_target_mode(target_mode_label) or '毒圈边'
    phases = CIRCLE_ENTRY_MODE_TO_REVERSE_PHASES[normalized]
    reverse = phases and phases[0] > 0
    candidates = []
    if target == '毒圈边' and not reverse:
        ratio = TARGET_RADIUS_RATIO
        return [('ring', circle.cx, circle.cy, circle.r * ratio)]
    if target == '毒圈中点' and not reverse:
        for ring in range(1, CENTER_TARGET_CANDIDATE_RINGS + 1):
            r = circle.r * CENTER_TARGET_RADIUS_RATIO * ring / CENTER_TARGET_CANDIDATE_RINGS
            for angle_index in range(CENTER_TARGET_CANDIDATE_ANGLES):
                angle = 2 * math.pi * angle_index / CENTER_TARGET_CANDIDATE_ANGLES
                candidates.append(('point', circle.cx + r * math.cos(angle), circle.cy + r * math.sin(angle)))
        return candidates
    # 反跑：目标在毒圈外 1.6R 的环上，默认取"朝安全区中心方向的反向点"
    ratio = REVERSE_TARGET_RADIUS_RATIO if reverse else TARGET_RADIUS_RATIO
    candidates.append(('ring', circle.cx, circle.cy, circle.r * ratio))
    return candidates


def nearest_candidate(candidates, player):
    """从候选中选离玩家最近的（原版按路径规划在候选里挑可走点）。"""
    if not candidates:
        return None
    def dist(c):
        if c[0] == 'ring':
            _, cx, cy, r = c
            d = math.hypot(player[0] - cx, player[1] - cy)
            ripple = r  # 环半径
            return abs(d - ripple)
        return math.hypot(c[1] - player[0], c[2] - player[1])
    return min(candidates, key=dist)


def decide(circle, player, *, entry_mode, target_mode='毒圈边', phase=None,
           outside_count=0, inside_margin=INSIDE_MARGIN, outside_confirm=OUTSIDE_CONFIRM):
    """核心决策：玩家在圈内等；圈外按模式和阶段进圈。"""
    if circle is None or player is None:
        return CircleDecision('wait', None, '未识别到安全区或玩家')
    if circle.contains(player, inside_margin):
        return CircleDecision('wait', None, '玩家在安全区内')
    normalized = normalize_circle_entry_mode(entry_mode)
    if normalized is None:
        return CircleDecision('wait', None, f'未知进圈方式：{entry_mode!r}')
    if normalized == '原地等死':
        return CircleDecision('die', None, '原地等死')
    phases = CIRCLE_ENTRY_MODE_TO_REVERSE_PHASES[normalized]
    if phases[0] > 0:
        if phase is None:
            return CircleDecision('wait', None, '尚未识别安全区阶段')
        if phase not in phases:
            return CircleDecision('wait', None, f'当前阶段 {phase} 不在反跑阶段 {phases}')
    if outside_count < outside_confirm:
        return CircleDecision('wait', None, f'圈外确认中 {outside_count}/{outside_confirm}')
    candidates = entry_target_point(circle, normalized, target_mode)
    chosen = nearest_candidate(candidates, player)
    if chosen is None:
        return CircleDecision('wait', None, '没有可用进圈终点')
    if chosen[0] == 'ring':
        _, cx, cy, r = chosen
        dx, dy = player[0] - cx, player[1] - cy
        length = math.hypot(dx, dy) or 1.0
        target = (cx + dx / length * r, cy + dy / length * r)
    else:
        target = (chosen[1], chosen[2])
    return CircleDecision('run', target, f'{normalized}/{target_mode} -> {target[0]:.0f},{target[1]:.0f}')


def load_phase_templates(image_dir):
    """读取 image/circle_phase_1..6.png（RGBA，alpha 作掩码），返回 {阶段: (bgr, mask)}。"""
    from pathlib import Path
    result = {}
    for phase in range(1, 7):
        path = Path(image_dir) / f'circle_phase_{phase}.png'
        if not path.is_file():
            continue
        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.ndim == 3 and img.shape[2] == 4:
            bgr = img[:, :, :3].copy()
            mask = img[:, :, 3].copy()
        else:
            bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            mask = np.full(bgr.shape[:2], 255, np.uint8)
        result[phase] = (bgr, mask)
    return result


def _binary_text(patch, min_rgb=110, max_diff=50):
    """把「白色系文字」二值化：三通道都够亮且通道差不大（原版 text_min_rgb/text_max_channel_diff）。"""
    if patch.ndim == 2:
        gray = patch
        return ((gray >= min_rgb) & (gray <= 254)).astype(np.uint8) * 255
    rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB).astype(np.int16)
    lo = rgb.min(axis=2)
    hi = rgb.max(axis=2)
    mask = (lo >= min_rgb) & ((hi - lo) <= max_diff) & (hi < 255)
    return mask.astype(np.uint8) * 255


def phase_from_template(frame, roi=(1810, 740, 1905, 790), templates=None, *,
                        threshold=0.78, margin=0.05):
    """识别当前安全区阶段（1~6）：在 ROI 里对六个阶段模板做二值化模板匹配。

    原版模板是白色半透明文字（含 alpha）；直接对彩色图做带掩码匹配时，白色高亮会
    让不匹配的模板也得到虚高分。这里先把 ROI 与模板都二值化成"字形掩码"，
    再用 TM_CCOEFF_NORMED：字形一致 ≈ 1.0，不匹配 ≤ 0.93，最佳-次佳 < margin 则判
    为不确定返回 None。原版 ROI/阈值/裕量：1810,740,1905,790 / 0.78 / 0.05。
    """
    if frame is None or not templates or not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    x, y, w, h = (int(v) for v in roi)
    x, y = max(0, x), max(0, y)
    patch = frame[y:y + h, x:x + w]
    if patch.size == 0:
        return None
    patch_bin = _binary_text(patch)
    if int((patch_bin > 0).sum()) < 20:
        return None
    scores = {}
    for phase, template in templates.items():
        bgr, mask = template if isinstance(template, tuple) else (template, None)
        if mask is None:
            tpl_bin = _binary_text(bgr)
        else:
            tpl_bin = (mask > 0).astype(np.uint8) * 255
        th, tw = tpl_bin.shape[:2]
        if patch_bin.shape[0] < th or patch_bin.shape[1] < tw or int((tpl_bin > 0).sum()) < 10:
            continue
        try:
            result = cv2.matchTemplate(patch_bin, tpl_bin, cv2.TM_CCOEFF_NORMED)
        except cv2.error:
            continue
        _, max_val, _, _ = cv2.minMaxLoc(result)
        if np.isfinite(max_val):
            scores[phase] = float(max_val)
    if not scores:
        return None
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    best_phase, best_score = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    if best_score < threshold or best_score - second < margin:
        return None
    return best_phase



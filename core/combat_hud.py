"""只读 capture_game_screen 的 1920×1080 BGR 帧，不读背包、快捷栏或上一帧。"""
import cv2
import numpy as np


# 血条右上的医疗十字。跳伞时也有这块面板，但没有左侧地面姿态标志。
_CROSS = np.zeros((20, 22), np.uint8)
_CROSS[:, 9:13] = 1
_CROSS[8:12, 3:20] = 1


def _ground_hud(frame):
    # 生命条左端必须有实际填色，不能只剩灰底、扣血斜纹或黑屏。
    red = frame[1029:1051, 756:784, 2]
    fill = red[2:-2].mean()
    if fill < 145 or fill - max(red[0].mean(), red[-1].mean()) < 32:
        return False
    cross = cv2.cvtColor(frame[996:1016, 1096:1118], cv2.COLOR_BGR2GRAY)
    if np.ptp(cross) < 14 or cv2.matchTemplate(cross, _CROSS, cv2.TM_CCOEFF_NORMED)[0, 0] < .60:
        return False
    # 只检查姿态栏是否点亮，不推断人称。过亮背景连到边界时放弃。
    stance = cv2.inRange(frame[975:1026, 707:750], (177, 177, 177), (255, 255, 255))
    stats = cv2.connectedComponentsWithStats(stance)[2]
    return any(2 <= x <= 10 and 2 <= y <= 9 and 20 <= w <= 37 and 34 <= h <= 45
               and 220 <= area <= 480 for x, y, w, h, area in stats[1:])


def _normalized(mask):
    x, y, w, h = cv2.boundingRect(mask)
    return cv2.resize(mask[y:y+h, x:x+w], (14, 24), interpolation=cv2.INTER_AREA)


def _digits():
    # 仅做小块字形比对，不启动 OCR 进程。两种笔画粗细，按 0..9 排列。
    samples = []
    for thickness in (2, 4):
        for digit in '0123456789':
            mask = np.zeros((40, 32), np.uint8)
            cv2.putText(mask, digit, (2, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, thickness)
            samples.append(_normalized(mask))
    return np.asarray(samples, np.float32) / 255


_DIGITS = _digits()


def _digit(mask):
    h, w = mask.shape
    if not .18 <= w/h <= .88:
        return None
    sample = _normalized(mask).astype(np.float32) / 255
    errors = np.abs(_DIGITS - sample).mean(axis=(1, 2)).reshape(2, 10).min(axis=0)
    best = errors.argmin()
    # 只需分零与正数。0 必须有完整贯通中部的内孔，不能是残字、8 或实心块。
    if errors[best] > .21 or abs(errors[0] - errors[1:].min()) < .035:
        return None
    if best == 0:
        outside = cv2.copyMakeBorder(255-mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=255)
        if sample[7:17, 5:9].max() > .25 or cv2.connectedComponents(outside, connectivity=4)[0] != 3:
            return None
    return int(best)


def _number(mask, boxes):
    if not 1 <= len(boxes) <= 3:
        return None
    value = 0
    last = None
    for x, y, w, h, _ in boxes:
        if abs(h-boxes[0][3]) > 3 or abs(y-boxes[0][1]) > 3:
            return None
        if last is not None and not 1 <= x-last <= 9:
            return None
        digit = _digit(mask[y:y+h, x:x+w])
        if digit is None or (not value and not digit and len(boxes) > 1):
            return None
        value = value * 10 + digit
        last = x+w
    return value


def _throwable_icon(mask):
    # 仅接受实心主体，避免把大号弹匣数（特别是 0 和 8）当作投掷物。
    h, w = mask.shape
    if not 21 <= h <= 36 or not .36 <= w/h <= .92:
        return False
    icon = cv2.resize(mask, (16, 24), interpolation=cv2.INTER_AREA) > 127
    if icon[11:21, 3:12].mean() < .85 or icon[:6, :3].mean() >= .1:
        return False
    lever = (icon[:5, 4:10].mean() > .45 and icon[3:10, 13:].mean() > .2
             and icon[4:8, 10:13].mean() < .6)
    # 短圆雷体；或带侧柄的罐状物、窄颈带肩的瓶状物。
    if lever and w/h >= .52 and icon[21:, :3].mean() < .35 and icon[21:, 13:].mean() < .35:
        return True
    neck = (icon[:7, 6:10].mean() > .8 and icon[:6, 12:].mean() < .1
            and icon[3:6, :5].mean() < .1 and icon[6:10, 3:13].mean() > .65)
    return w/h <= .65 and icon[10:24, 1:15].mean() > .9 and (lever or neck)


def _held(white, red):
    # 大字弹匣、右侧小字备弹。多余、贴边或未读出的字符均不触发切换。
    mask = cv2.bitwise_or(white, red)
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    boxes = sorted(map(tuple, stats[stats[:, 4] >= 8].tolist()))
    if not 2 <= len(boxes) <= 6 or any(y == 0 or y+h >= len(mask) or h < 11
                                      for x, y, w, h, _ in boxes):
        return None
    x, y, w, h, area = boxes[0]
    if not 12 <= x <= 80 or not 21 <= y+h <= 40:
        return None
    sx, sy, _, sh, _ = boxes[1]
    if (len(boxes) == 2 and not red.any() and _throwable_icon(white[y:y+h, x:x+w])
            and 3 <= sx-x-w <= 16 and 12 <= sh <= 28 and abs(sy+sh-y-h) <= 5
            and _number(white, boxes[1:])):
        return 'throwable'
    magazine = [box for box in boxes if box[3] >= 21]
    reserve = boxes[len(magazine):]
    if not magazine or not reserve or magazine != boxes[:len(magazine)]:
        return None
    rx, ry, _, rh, _ = reserve[0]
    gap = rx - (magazine[-1][0] + magazine[-1][2])
    if not (4 <= gap <= 24 and 76 <= rx <= 121 and rh <= h-4 and abs(y+h-ry-rh) <= 7):
        return None
    loaded = _number(mask, magazine)
    spare = _number(mask, reserve)
    if loaded is None or spare is None:
        return None
    if loaded:
        return 'gun' if not red[:, :rx].any() else None
    # 空匣要有红色 0，且不能以「没有读到备弹」代替明确的 0。
    if cv2.countNonZero(red[y:y+h, x:x+w]) < .85 * area:
        return None
    return 'reload' if spare else 'empty'


def combat_state(frame) -> str | None:
    """返回 hands / empty / reload / gun / throwable；HUD 不完整或有歧义返回 None。"""
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.shape != (1080, 1920, 3) or not _ground_hud(frame)):
        return None
    panel = frame[985:1028, 875:1045]
    white = cv2.inRange(panel, (173, 173, 173), (255, 255, 255))
    red = cv2.inRange(panel, (0, 0, 165), (130, 130, 255))
    if white.any() or red.any():
        return _held(white, red)

    # 只认可完整、仍可见的半透明栏及中心带暗边的亮点。局部黑块、淡字、
    # 物品切换动画等不能因二值化后没有数字就回退为空手。
    gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    dot = cv2.cvtColor(frame[536:544, 956:964], cv2.COLOR_BGR2GRAY)
    # 贴脸时头发可能从半透明面板下穿过。在同一列核对上下亮度，
    # 允许部分列被暗背景遮住，但纯黑面板或残留的亮字不能通过。
    above = frame[980:984, 875:1045].mean(axis=(0, 2))
    below = panel[:4].mean(axis=(0, 2))
    visible = (below >= 15) & (above - below > 15)
    if (visible.mean() >= .25 and gray.max() < 160
            and dot[3:5, 3:5].mean() > 165 and dot.mean() < 105):
        return 'hands'
    return None

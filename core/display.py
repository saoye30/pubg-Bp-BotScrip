"""只读的 PUBG 客户区几何信息。截图与点击共用同一屏幕原点。"""
from dataclasses import dataclass

import cv2
import numpy as np
import psutil
import win32api
import win32con
import win32gui
import win32process


VIRTUAL_SIZE = (1920, 1080)


def normalize_frame(frame, source_size=None):
    """整幅有效画面映射到模板坐标，保留边缘 HUD。"""
    if frame is None or not frame.size:
        raise ValueError('截图为空')
    h, w = frame.shape[:2]
    if source_size is not None and (w, h) != tuple(source_size):
        raise ValueError('截图尺寸与游戏客户区不一致，已跳过本帧')
    if (w, h) == VIRTUAL_SIZE:
        return frame
    vw, vh = VIRTUAL_SIZE
    interpolation = cv2.INTER_AREA if w >= vw and h >= vh else cv2.INTER_CUBIC
    return cv2.resize(frame, VIRTUAL_SIZE, interpolation=interpolation)


def match_hud_template(frame, info, template, rect, threshold):
    """在归一化画面区域内匹配灰度模板，返回中心坐标和实际匹配尺寸。"""
    if template is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or info is None:
        return None
    left, top, right, bottom = rect
    region = frame[top:bottom, left:right]
    if not region.size:
        return None
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    w, h = info.get('content_size') or info.get('real_client_size') or VIRTUAL_SIZE
    vw, vh = VIRTUAL_SIZE
    th, tw = template.shape
    # 先匹配归一化坐标；兼容非 16:9 按高度等比布局和固定像素的 HUD。
    sizes = ((tw, th), (round(tw * vw * h / (vh * w)), th),
             (round(tw * vw / w), round(th * vh / h)))
    for width, height in dict.fromkeys(sizes):
        if not (12 <= width <= gray.shape[1] and 10 <= height <= gray.shape[0]):
            continue
        target = cv2.resize(template, (width, height), interpolation=cv2.INTER_AREA)
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(gray, target, cv2.TM_CCOEFF_NORMED))
        if score >= threshold:
            return left + x + width // 2, top + y + height // 2, width, height
    return None


def content_rect(frame):
    """只剔除有双侧黑边、且内沿有画面证据的居中 16:9 视口，返回 x,y,w,h。"""
    h, w = frame.shape[:2]
    vw, vh = VIRTUAL_SIZE
    cw, ch = min(w, round(h * vw / vh)), min(h, round(w * vh / vw))
    x, y = (w - cw) // 2, (h - ch) // 2
    if max(x, y) < 4:
        return 0, 0, w, h
    # 横向/纵向使用相同的稀疏采样；暗场、单侧黑块、原生超宽画面不裁切。
    rows = frame.transpose(1, 0, 2) if x else frame
    rows = rows[:, ::max(1, rows.shape[1] // 128)]
    start = x or y
    end = start + (cw if x else ch)
    if (rows[:start:3].max() <= 6 and rows[end::3].max() <= 6
            and (rows[start:start + 3].max(axis=2) > 16).mean() > .1
            and (rows[end - 3:end].max(axis=2) > 16).mean() > .1):
        return x, y, cw, ch
    return 0, 0, w, h


def _map_scale(info):
    """大地图按短边居中铺成正方形，不沿用全屏 HUD 的横向拉伸。"""
    w, h = info.get('content_size') or info.get('real_client_size') or VIRTUAL_SIZE
    vw, vh = VIRTUAL_SIZE
    side = min(w, h)
    return side * vw / (w * vh), side / h


def map_to_virtual(info, x, y):
    """校正后的地图画布坐标 → 普通整帧坐标，供统一的点击换算使用。"""
    sx, sy = _map_scale(info)
    cx, cy = (v / 2 for v in VIRTUAL_SIZE)
    return cx + (x - cx) * sx, cy + (y - cy) * sy


def map_view(frame, info):
    """仅在确认打开地图后还原地图比例；普通 HUD 仍用原帧。"""
    sx, sy = _map_scale(info)
    if sx == sy == 1:
        return frame
    vw, vh = VIRTUAL_SIZE
    # 与 map_to_virtual 相同的逆映射，使正方形地图上的圆仍为圆。
    transform = np.array([[sx, 0, (1 - sx) * vw / 2], [0, sy, (1 - sy) * vh / 2]])
    return cv2.warpAffine(frame, transform, VIRTUAL_SIZE, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


@dataclass(frozen=True)
class ClientArea:
    origin: tuple[int, int]
    size: tuple[int, int]
    primary: bool

    @property
    def bbox(self):
        x, y = self.origin
        w, h = self.size
        return x, y, x + w, y + h

    @property
    def warning(self):
        # 保留旧接口；现在所有客户区都走自动缩放，不再要求固定 16:9。
        return ''

    def window_info(self, map_size, rect=None):
        x, y, width, height = rect or (0, 0, *self.size)
        w, h = VIRTUAL_SIZE
        # 以客户区而非窗口外框为原点；保留 border 字段兼容原调用契约。
        return {'screen_pos': self.origin, 'border': (0, 0), 'real_client_size': self.size,
                'content_offset': (x, y), 'content_size': (width, height),
                'game_size': VIRTUAL_SIZE, 'map_offset': ((w - map_size) // 2, (h - map_size) // 2)}


def find_pubg_window():
    """只接受 TslGame.exe 的可见游戏窗口；控制台、文件夹和 Steam 也可能带 PUBG 字样。"""
    candidates = []
    try:
        foreground = win32gui.GetForegroundWindow()
    except (win32gui.error, OSError):
        foreground = 0

    def collect(hwnd, _):
        try:
            if not win32gui.IsWindowVisible(hwnd):
                return
            unreal = win32gui.GetClassName(hwnd) == 'UnrealWindow'
            if not unreal:
                title = win32gui.GetWindowText(hwnd).strip().casefold().replace('：', ':')
                if title not in ('pubg:绝地求生', 'pubg: battlegrounds', 'pubg'):
                    return
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            if not pid or psutil.Process(pid).name().casefold() != 'tslgame.exe':
                return
            _, _, w, h = win32gui.GetClientRect(hwnd)
            minimized = win32gui.IsIconic(hwnd)
            if not minimized and (w <= 0 or h <= 0):
                return
            # 最小化窗口仅供恢复；同类可用窗口中，前台优先于启动窗口的面积。
            active = not minimized and hwnd == foreground
            candidates.append((not minimized, unreal, active, w * h, hwnd))
        except (win32gui.error, psutil.Error, OSError):
            # 窗口可在枚举期间退出；无法核验来源时不向它发送输入。
            return

    try:
        win32gui.EnumWindows(collect, None)
    except (win32gui.error, OSError):
        return 0
    return max(candidates)[-1] if candidates else 0


def client_area(hwnd):
    if not hwnd or not win32gui.IsWindow(hwnd):
        raise ValueError('未检测到游戏窗口')
    if win32gui.IsIconic(hwnd):
        raise ValueError('游戏已最小化，请恢复窗口')
    _, _, w, h = win32gui.GetClientRect(hwnd)
    if w <= 0 or h <= 0:
        raise ValueError('游戏客户区为空')
    x, y = win32gui.ClientToScreen(hwnd, (0, 0))
    monitor = win32api.GetMonitorInfo(win32api.MonitorFromWindow(hwnd, win32con.MONITOR_DEFAULTTONEAREST))
    left, top, right, bottom = monitor['Monitor']
    if not (left <= x and top <= y and x + w <= right and y + h <= bottom):
        raise ValueError(f'客户区 {w}×{h} 超出单个显示器，请将游戏完整移入一块屏幕')
    return ClientArea((x, y), (w, h), bool(monitor['Flags'] & win32con.MONITORINFOF_PRIMARY))


def describe_window(hwnd, *, compact=False):
    try:
        area = client_area(hwnd)
    except (ValueError, win32gui.error) as exc:
        return str(exc)
    w, h = area.size
    label = f'{w}×{h}'
    if compact:
        return label + ' · 自动适配客户区'
    return f'{label} · 原点 {area.origin} · 自动缩放到 1920×1080 识别坐标'


def screen_point(info, x, y):
    """虚拟画面坐标 → 实际屏幕坐标，包含副屏的负原点。"""
    if info is None or x is None or y is None:
        return None, None
    sx, sy = info['screen_pos']
    bx, by = info['border']
    ox, oy = info.get('content_offset', (0, 0))
    w, h = info.get('content_size') or info.get('real_client_size') or info['game_size']
    vw, vh = VIRTUAL_SIZE
    return sx + bx + ox + int(x * w / vw), sy + by + oy + int(y * h / vh)

# -*- coding: utf-8 -*-
"""每日补给领取（按原版引擎 ops.daily 的流程复刻）。

流程与原版一致：大厅入口 → 活动中心 → 每日补给页 → 循环点亮着的领取按钮 → 关闭退出。
识别"只点亮的可领取"三道关：
  1) 只在右侧领取列 ROI（1700,300,1860,1010）里找模板；
  2) 模板匹配 补给领取.bmp / 补给领取-繁.bmp（阈值 0.85）；
  3) 按钮区域亮像素足够（V>=150 的像素 >= 30），暗掉的已领取按钮不点。
其余坐标/阈值来自原版 build_default_config() 的 daily_supply_* 默认值。
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

BEIJING = timezone(timedelta(hours=8))
DEFAULT_STATE_PATH = Path(__file__).resolve().parent.parent / 'daily_supply_state.json'

# 原版默认配置
ACTIVITY_CENTER_POINT = (1704, 47)       # 大厅右上角「活动中心」
CLAIM_ENTRY_THRESHOLD = 0.6              # 每日补给入口模板阈值
CLAIM_THRESHOLD = 0.85                   # 领取按钮模板阈值
CLAIM_ROI = (1700, 300, 1860, 1010)      # x, y, w, h —— 右侧领取列
TITLE_ROI = (420, 235, 690, 320)         # 「每日补给」标题区
ACTIVITY_TITLE_ROI = (780, 35, 1150, 185)
CLOSE_ROI = (98, 1020, 222, 1078)        # 页脚返回/关闭
BRIGHT_V = 150
BRIGHT_MIN_PX = 30
MAX_CLAIMS = 20
SAME_BUTTON_RADIUS = 30
ENTRY_TEMPLATE = 'daily_supply_entry.png'
CLAIM_TEMPLATES = ('daily_supply_claim.bmp', 'daily_supply_claim_trad.bmp')
PAGE_KEYWORDS = ('每日补给',)
ACTIVITY_KEYWORDS = ('活动中心',)


class DailySupplyGate:
    """有没有到点、今天领没领。只记日期，不记其它。"""

    def __init__(self, path=DEFAULT_STATE_PATH):
        self.path = Path(path)

    def _read(self):
        try:
            data = json.loads(self.path.read_text(encoding='utf-8'))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self, data):
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix='.daily-', suffix='.tmp')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump(data, stream, ensure_ascii=False)
            os.replace(tmp, self.path)
        finally:
            Path(tmp).unlink(missing_ok=True)

    def last_claimed_date(self):
        value = self._read().get('last_claimed_date')
        return value if isinstance(value, str) else ''

    def due(self, enabled, time_text, now=None):
        """到点且今天没领 -> True。时间按北京时间算。"""
        if not enabled:
            return False
        local = (now or datetime.now(BEIJING)).astimezone(BEIJING)
        return local.strftime('%H:%M') >= time_text and self.last_claimed_date() != local.date().isoformat()

    def mark_claimed(self, now=None):
        local = (now or datetime.now(BEIJING)).astimezone(BEIJING)
        self._write({'last_claimed_date': local.date().isoformat()})


class DailySupplyRunner:
    """在已经检测到大屏大厅之后执行领取；所有屏幕操作都经过 bot 的真人化原语。"""

    def __init__(self, bot):
        self.bot = bot

    # ---- 基础能力（测试可单独替换） ----
    def _frame(self):
        img, info = self.bot.capture_game_screen()
        return img, info

    def _click_virtual(self, info, x, y, label=''):
        if info is None:
            return False
        win_x, win_y = info['screen_pos']
        bor_x, bor_y = info['border']
        real_w, real_h = info['real_client_size']
        sx = int(win_x + bor_x + x * real_w / 1920.0)
        sy = int(win_y + bor_y + y * real_h / 1080.0)
        self.bot._human_click(sx, sy)
        return True

    def _wait(self, seconds):
        return self.bot._wait_while_running(seconds)

    def _stopped(self):
        return bool(self.bot.check_interrupt())

    def _template(self, name):
        return self.bot._load_img(name)

    def _match_in_roi(self, frame, template, roi, threshold):
        """在 ROI 内做模板匹配，返回命中的虚拟坐标列表 [(cx, cy, score)]。"""
        if frame is None or template is None:
            return []
        x, y, w, h = (int(v) for v in roi)
        x, y = max(0, x), max(0, y)
        roi_img = frame[y:y + h, x:x + w]
        th, tw = template.shape[:2]
        if roi_img.size == 0 or roi_img.shape[0] < th or roi_img.shape[1] < tw:
            return []
        result = cv2.matchTemplate(roi_img, template, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(result >= threshold)
        hits = []
        for py, px in zip(ys, xs):
            score = float(result[py, px])
            cx, cy = x + int(px) + tw // 2, y + int(py) + th // 2
            if all((cx - ox) ** 2 + (cy - oy) ** 2 > SAME_BUTTON_RADIUS ** 2 for ox, oy, _ in hits):
                hits.append((cx, cy, score))
        hits.sort(key=lambda item: -item[2])
        return hits

    def _bright_enough(self, frame, cx, cy, radius=18):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        x, y = max(0, cx - radius), max(0, cy - radius)
        patch = hsv[y:cy + radius, x:cx + radius, 2]
        return int((patch >= BRIGHT_V).sum()) >= BRIGHT_MIN_PX

    def _ocr_text(self, frame, roi):
        try:
            from core.screen_ocr import chunks_for, read_words
            words = read_words(frame)
            if words is None:
                return []
            zh, en = words
            x, y, w, h = roi
            return [t for t, bx, by, bw, bh, *_ in chunks_for(zh + list(en))
                    if x <= bx <= x + w and y <= by <= y + h]
        except Exception:
            return []

    def _has_keyword(self, frame, roi, keywords):
        return any(any(k in text for k in keywords) for text in self._ocr_text(frame, roi))

    # ---- 页面判定 ----
    def is_daily_page(self, frame):
        if frame is None:
            return False
        if self._has_keyword(frame, TITLE_ROI, PAGE_KEYWORDS):
            return True
        return bool(self.find_claims(frame))

    def find_entry(self, frame):
        template = self._template(ENTRY_TEMPLATE)
        if frame is None or template is None:
            return None
        h, w = template.shape[:2]
        result = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val < CLAIM_ENTRY_THRESHOLD:
            return None
        return int(max_loc[0] + w // 2), int(max_loc[1] + h // 2)

    def find_claims(self, frame):
        """右侧领取列里所有"亮着的"可领取按钮（去重后按 y 从上到下）。"""
        if frame is None:
            return []
        hits = []
        for name in CLAIM_TEMPLATES:
            template = self._template(name)
            for cx, cy, score in self._match_in_roi(frame, template, CLAIM_ROI, CLAIM_THRESHOLD):
                if all((cx - ox) ** 2 + (cy - oy) ** 2 > SAME_BUTTON_RADIUS ** 2 for ox, oy, _, _ in hits):
                    hits.append((cx, cy, score, name))
        lit = [hit for hit in hits if self._bright_enough(frame, hit[0], hit[1])]
        lit.sort(key=lambda item: item[1])
        return [(cx, cy) for cx, cy, _, _ in lit]

    # ---- 流程 ----
    def maybe_claim(self, now=None):
        """供大厅循环调用：未到点/今天已领返回 'skipped'。"""
        strategy = getattr(self.bot, 'strategy', None)
        if strategy is None:
            return 'skipped'
        gate = getattr(self.bot, '_daily_gate', None)
        if gate is None or not gate.due(strategy.daily_supply, strategy.daily_supply_time, now):
            return 'skipped'
        return self.claim(now)

    def claim(self, now=None):
        if self._stopped():
            return 'aborted'
        img, info = self._frame()
        if img is None:
            return 'aborted'
        # 1) 大厅 → 活动中心
        self._click_virtual(info, *ACTIVITY_CENTER_POINT, '活动中心')
        if not self._wait(2.5):
            return 'aborted'
        img, info = self._frame()
        if img is None:
            return 'aborted'
        if not self._has_keyword(img, ACTIVITY_TITLE_ROI, ACTIVITY_KEYWORDS) and self.find_entry(img) is None:
            self._close_popup(info)
            return 'open_failed_in_lobby'
        # 2) 活动中心 → 每日补给页
        entry = self.find_entry(img)
        if entry is None:
            # 活动中心里没有「每日补给」入口：退出回大厅
            self._close_popup(info)
            return 'open_failed_in_lobby'
        self._click_virtual(info, entry[0], entry[1], '每日补给')
        if not self._wait(2.0):
            return 'aborted'
        img, info = self._frame()
        if img is None or not self.is_daily_page(img):
            self._close_popup(info)
            return 'deferred_uncertain'
        # 3) 循环领亮着的按钮
        claimed = 0
        tried = []
        while claimed < MAX_CLAIMS and not self._stopped():
            img, info = self._frame()
            if img is None:
                return 'deferred_uncertain'
            claims = [c for c in self.find_claims(img)
                      if all((c[0] - tx) ** 2 + (c[1] - ty) ** 2 > SAME_BUTTON_RADIUS ** 2 for tx, ty in tried)]
            if not claims:
                break
            cx, cy = claims[0]
            tried.append((cx, cy))
            self._click_virtual(info, cx, cy, '领取')
            claimed += 1
            if not self._wait(1.2):
                return 'aborted'
        # 4) 关闭退出
        self._close_popup(info)
        if not self._wait(1.0):
            return 'aborted'
        img, info = self._frame()
        if img is not None and self.bot.find_image(img, 'start_btn')[0]:
            gate = getattr(self.bot, '_daily_gate', None)
            if gate is not None:
                gate.mark_claimed(now)
            return 'completed'
        return 'exit_blocked' if claimed else 'pending_progress'

    def _close_popup(self, info):
        if info is None:
            return False
        self._click_virtual(info, CLOSE_ROI[0] + CLOSE_ROI[2] // 2, CLOSE_ROI[1] + CLOSE_ROI[3] // 2, '关闭')
        if not self._wait(0.8):
            return False
        self.bot.human_key_tap('esc')
        return bool(self._wait(0.5))

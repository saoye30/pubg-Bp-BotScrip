"""每五局检查一次个人伤害。只保存局数和识别值，不保存截图。"""
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from core.bp import parse_bp
from core.screen_ocr import chunks_for, read_words


GROUP_SIZE = 5


def _valid(value):
    return type(value) is int and 0 <= value <= 9999


def _valid_bp(value):
    return type(value) is int and 0 <= value <= 999999


@dataclass(frozen=True)
class DamageState:
    rounds: tuple = ()  # None 表示未知，0 表示确认零伤害
    active: bool = False
    readings: tuple = ()  # 同一局多个页面读数冲突则判为未知
    total_matches: int = 0  # 累计已结束对局，用于控制台概览

    bp_readings: tuple = ()  # 与本局伤害一起暂存，回到大厅原子提交
    total_bp: int = 0
    bp_matches: int = 0
    last_bp: int | None = None

    @property
    def blocked(self):
        return len(self.rounds) == GROUP_SIZE and not any(self.rounds)

    @property
    def summary(self):
        values = ['?' if n is None else str(n) for n in self.rounds]
        if self.active:
            values.append('…')
        return '  /  '.join(values + ['—'] * (GROUP_SIZE - len(values)))


class DamageGate:
    """单工作线程写入，界面只读取不可变快照。失败时不覆盖原记录。"""
    def __init__(self, path):
        self.path = Path(path)
        try:
            data = json.loads(self.path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            self.state = DamageState()
            return
        if not (isinstance(data, dict) and type(data.get('active')) is bool
                and isinstance(data.get('rounds'), list) and len(data['rounds']) <= GROUP_SIZE
                and all(n is None or _valid(n) for n in data['rounds'])
                and isinstance(data.get('readings'), list) and len(data['readings']) <= 2
                and type(data.get('total_matches', 0)) is int and data.get('total_matches', 0) >= 0
                and all(_valid(n) for n in data['readings'])
                and isinstance(data.get('bp_readings', []), list) and len(data.get('bp_readings', [])) <= 2
                and all(_valid_bp(n) for n in data.get('bp_readings', []))
                and (data['active'] or not data.get('bp_readings'))
                and type(data.get('bp_matches', 0)) is int
                and 0 <= data.get('bp_matches', 0) <= data.get('total_matches', 0)
                and type(data.get('total_bp', 0)) is int
                and 0 <= data.get('total_bp', 0) <= data.get('bp_matches', 0) * 999999
                and (data.get('last_bp') is None or _valid_bp(data['last_bp']))
                and (not data['active'] or len(data['rounds']) < GROUP_SIZE)
                and (data['active'] or not data['readings'])):
            raise ValueError(f'伤害记录格式错误，已禁止自动匹配：{self.path}')
        self.state = DamageState(tuple(data['rounds']), data['active'], tuple(data['readings']),
                                 data.get('total_matches', 0), tuple(data.get('bp_readings', [])),
                                 data.get('total_bp', 0), data.get('bp_matches', 0), data.get('last_bp'))

    def _save(self, state):
        fd, name = tempfile.mkstemp(dir=self.path.parent, prefix='.damage-', suffix='.tmp')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(asdict(state), f)
            os.replace(name, self.path)
            self.state = state
        finally:
            Path(name).unlink(missing_ok=True)

    def begin(self):
        if self.state.blocked:
            raise RuntimeError('本组无已确认伤害，禁止开始新局')
        if not self.state.active:
            rounds = self.state.rounds if len(self.state.rounds) < GROUP_SIZE else ()
            self._save(replace(self.state, rounds=rounds, active=True))

    def observe(self, damage, *, bp=None):
        s = self.state
        if not s.active:
            return
        if _valid(damage) and damage not in s.readings and len(s.readings) < 2:
            s = replace(s, readings=(*s.readings, damage))
        if _valid_bp(bp) and bp not in s.bp_readings and len(s.bp_readings) < 2:
            s = replace(s, bp_readings=(*s.bp_readings, bp))
        if s is not self.state:
            self._save(s)

    def finish(self):
        s = self.state
        if s.active:
            value = s.readings[0] if len(s.readings) == 1 else None
            bp = s.bp_readings[0] if len(s.bp_readings) == 1 else None
            self._save(DamageState((*s.rounds, value), total_matches=s.total_matches + 1,
                                   total_bp=s.total_bp + (bp or 0), last_bp=bp,
                                   bp_matches=s.bp_matches + int(bp is not None)))
            if bp is not None:
                print(f'本局 BP：+{bp} · 累计 BP：{self.state.total_bp:,}')
            else:
                print('本局 BP 未确认，累计值不变。')
            print(f'本组第 {len(self.state.rounds)} 局伤害：{value if value is not None else "未知"} | {self.state.summary}')
        return not self.state.blocked

    def review(self, damage):
        if self.state.blocked and _valid(damage) and damage > 0:
            self._save(replace(self.state, rounds=()))
            return True
        return False


# 不用整页正则搜索最近的数字，避免误读淘汰数、排名或其他玩家的伤害。
_LABEL = re.compile(r'(?:对玩家造成的伤害|造成的伤害|造成伤害|总伤害|伤害)(?:量|值)?[:]?([0-9]{1,4})?')


def parse_damage(words, english=()):
    chunks = list(chunks_for(words))
    # 中文引擎可能漏掉独立的两位数。英文引擎只补空白处，不覆盖中文标签或数字。
    for box in chunks_for(english):
        x, y, r, b, text = box
        if not re.fullmatch(r'[0-9]{1,4}', text):
            continue
        overlaps = [item for item in chunks if min(item[2], r) > max(item[0], x)
                    and min(item[3], b) > max(item[1], y)]
        if not overlaps:
            chunks.append(box)
        elif any(item[-1].isdigit() and item[-1] != text for item in overlaps):
            # 冲突只使该位置失效，不因无关统计项而丢掉整页。
            for item in overlaps:
                if item[-1].isdigit():
                    chunks[chunks.index(item)] = (*item[:4], '?')
    labels = [(box, m) for box in chunks if (m := _LABEL.fullmatch(box[-1]))]
    if len(labels) != 1:
        return None
    (x, y, r, b, _), match = labels[0]
    if match[1]:
        return int(match[1])
    h = b-y
    candidates = []
    for left, top, right, bottom, text in chunks:
        if not re.fullmatch(r'[0-9]{1,4}', text):
            continue
        # 同一行右侧，或在同一统计栏的正上方/下方。多个候选一律不猜。
        in_row = abs(top+bottom-y-b) <= h and 0 <= left-r <= 4*h
        in_column = (x - .35*h <= (left+right)/2 <= r + .35*h
                     and 0 <= max(y-bottom, top-b) <= 2.5*h)
        if in_row or in_column:
            candidates.append(int(text))
    return candidates[0] if len(candidates) == 1 else None


def read_settlement(frame):
    """两个指标共用一次 OCR；缺少任一指标不影响另一个。"""
    words = read_words(frame)
    return (parse_damage(*words), parse_bp(*words)) if words is not None else (None, None)


def read_damage(frame):
    words = read_words(frame)
    return parse_damage(*words) if words is not None else None


class HistoryPageMissing(ValueError):
    """当前画面没有比赛列表表头，可以尝试进入比赛记录。"""


class HistoryScrollRequired(ValueError):
    """已确认表头，但列表并非从最新一行开始。"""
    def __init__(self, message, point):
        super().__init__(message)
        self.point = point


def read_match_history(frame):
    """只认比赛记录表头和前五行；返回从新到旧的伤害，不读取右侧汇总。"""
    words = read_words(frame, restore=True)
    if words is None:
        raise ValueError('战绩文字识别不可用，请检查 Windows 简体中文 OCR。')
    zh, en = (list(chunks_for(items)) for items in words)
    height, width = frame.shape[:2]
    # 同一行的列标题定位伤害列，避免把平均伤害、淘汰数或时长当成个人伤害。
    headers = [(x, y, r, b) for x, y, r, b, t in zh
               if t == '伤害' and y < height * .35 and x < width * .7]
    if len(headers) != 1:
        raise HistoryPageMissing('未定位到比赛记录的伤害表头。')
    x, y, r, b = headers[0]
    cx, cy = (x+r)/2, (y+b)/2
    labels = {t: (l+right)/2 for l, top, right, bottom, t in zh if abs((top+bottom)/2-cy) < b-y}
    clock = labels.get('游戏时长', 0)
    if not (0 < labels.get('淘汰数', 0) < labels.get('协助次数', 0) < cx < clock < width):
        raise HistoryPageMissing('未定位到完整的比赛记录表头。')
    gap = clock - cx
    # 时长一列的亮字行独立定位每场，OCR 漏读一行时禁止用第六场顶替。
    roi = frame[int(b):, int(clock-.25*gap):int(clock+.25*gap), 1]
    rows = np.flatnonzero((roi > 150).sum(axis=1) >= 4)
    bands = [band for band in np.split(rows, np.flatnonzero(np.diff(rows) > 3)+1)
             if len(band) >= .009 * height]
    if len(bands) < GROUP_SIZE:
        raise ValueError('比赛记录不足 5 行或被遮挡，请显示最近 5 场后重试。')
    centers = np.array([int(b) + (row[0]+row[-1])/2 for row in bands[:GROUP_SIZE]])
    pitch = float(np.median(np.diff(centers)))
    scroll_point = round(cx), round(centers[2])
    if not (.05*height < pitch < .15*height and .65*pitch < centers[0]-cy < .95*pitch
            and np.max(abs(np.diff(centers)-pitch)) < .09*pitch):
        raise HistoryScrollRequired('比赛列表未对齐。', scroll_point)
    # 首行上边缘右侧是滚动条滑块；下滚整行时仅凭文字位置无法区分新旧比赛。
    strip = frame[round(cy+.34*pitch):round(cy+.58*pitch),
                  round(clock+.57*gap):round(clock+.74*gap), 1]
    if not strip.size or not np.any((strip > 55).mean(axis=0) > .8):
        raise HistoryScrollRequired('比赛列表尚未到顶部。', scroll_point)
    result = []
    for center in centers:
        values = {int(t) for l, top, right, bottom, t in zh + en
                  if abs((l+right)/2-cx) < gap*.20 and abs((top+bottom)/2-center) < pitch*.24
                  and re.fullmatch(r'[0-9]{1,4}', t)}
        result.append(values.pop() if len(values) == 1 else None)
    return tuple(result)

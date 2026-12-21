"""每五局检查一次个人伤害。只保存局数和识别值，不保存截图。"""
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import re
import tempfile

from core.screen_ocr import chunks_for, read_words


GROUP_SIZE = 5


def _valid(value):
    return type(value) is int and 0 <= value <= 9999


@dataclass(frozen=True)
class DamageState:
    rounds: tuple = ()  # None 表示未知，0 表示确认零伤害
    active: bool = False
    readings: tuple = ()  # 同一局多个页面读数冲突则判为未知
    total_matches: int = 0  # 累计已结束对局，用于控制台概览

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
                and (not data['active'] or len(data['rounds']) < GROUP_SIZE)
                and (data['active'] or not data['readings'])):
            raise ValueError(f'伤害记录格式错误，已禁止自动匹配：{self.path}')
        self.state = DamageState(tuple(data['rounds']), data['active'], tuple(data['readings']),
                                 data.get('total_matches', 0))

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
            self._save(DamageState(rounds, True, (), self.state.total_matches))

    def observe(self, damage):
        s = self.state
        if s.active and _valid(damage) and damage not in s.readings and len(s.readings) < 2:
            self._save(replace(s, readings=(*s.readings, damage)))

    def finish(self):
        s = self.state
        if s.active:
            value = s.readings[0] if len(s.readings) == 1 else None
            self._save(DamageState((*s.rounds, value), total_matches=s.total_matches + 1))
            print(f'本组第 {len(self.state.rounds)} 局伤害：{value if value is not None else "未知"} | {self.state.summary}')
        return not self.state.blocked

    def review(self, damage):
        if self.state.blocked and _valid(damage) and damage > 0:
            self._save(DamageState(total_matches=self.state.total_matches))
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


def read_damage(frame):
    words = read_words(frame)
    return parse_damage(*words) if words is not None else None

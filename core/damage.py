"""挂机结算统计。只保存局数和识别值，不保存截图。"""
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import re
import tempfile

from core.bp import parse_bp
from core.screen_ocr import chunks_for, read_words


def _valid(value):
    return type(value) is int and 0 <= value <= 9999


def _valid_bp(value):
    return type(value) is int and 0 <= value <= 999999


@dataclass(frozen=True)
class DamageState:
    active: bool = False
    readings: tuple = ()  # 同一局多个页面读数冲突则判为未知
    total_matches: int = 0  # 累计已结束对局，用于控制台概览

    bp_readings: tuple = ()  # 与本局伤害一起暂存，回到大厅原子提交
    total_bp: int = 0
    bp_matches: int = 0
    last_bp: int | None = None

    total_damage: int = 0
    damage_matches: int = 0
    last_damage: int | None = None


def _load_state(data):
    if not isinstance(data, dict) or type(data.get('active')) is not bool:
        raise ValueError('缺少对局状态')
    # 旧版只留有最后一组伤害；首次保存后不再写入 rounds。
    if 'rounds' in data and 'total_damage' not in data:
        rounds = data['rounds']
        if not (isinstance(rounds, list) and len(rounds) <= 5
                and all(n is None or _valid(n) for n in rounds)):
            raise ValueError('旧版伤害记录无效')
        confirmed = [n for n in rounds if n is not None]
        data.setdefault('total_matches', len(rounds))
        data.update(total_damage=sum(confirmed), damage_matches=len(confirmed),
                    last_damage=rounds[-1] if rounds else None)
    matches = data.get('total_matches')
    if type(matches) is not int or matches < 0:
        raise ValueError('对局数无效')
    for key, valid, limit in (('damage', _valid, 9999), ('bp', _valid_bp, 999999)):
        readings = data.get('readings') if key == 'damage' else data.get('bp_readings', [])
        count = data.get(key + '_matches', 0)
        total = data.get('total_' + key, 0)
        last = data.get('last_' + key)
        if not (isinstance(readings, list) and len(readings) <= 2 and all(map(valid, readings))
                and (data['active'] or not readings)
                and type(count) is int and 0 <= count <= matches
                and type(total) is int and 0 <= total <= count * limit
                and (last is None or (valid(last) and count > 0 and last <= total))):
            raise ValueError(f'{key} 统计无效')
    return DamageState(active=data['active'], total_matches=matches,
                       readings=tuple(data['readings']), bp_readings=tuple(data.get('bp_readings', [])),
                       total_bp=data.get('total_bp', 0), bp_matches=data.get('bp_matches', 0),
                       last_bp=data.get('last_bp'), total_damage=data['total_damage'],
                       damage_matches=data['damage_matches'], last_damage=data.get('last_damage'))


class DamageGate:
    """单工作线程写入，界面只读取不可变快照。失败时不覆盖原记录。"""
    def __init__(self, path):
        self.path = Path(path)
        try:
            self.state = _load_state(json.loads(self.path.read_text(encoding='utf-8')))
        except FileNotFoundError:
            self.state = DamageState()
        except (ValueError, KeyError) as exc:
            raise ValueError(f'结算记录格式错误：{self.path}') from exc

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
        if not self.state.active:
            self._save(replace(self.state, active=True))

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
        if not s.active:
            return
        damage = s.readings[0] if len(s.readings) == 1 else None
        bp = s.bp_readings[0] if len(s.bp_readings) == 1 else None
        self._save(DamageState(
            total_matches=s.total_matches + 1,
            total_damage=s.total_damage + (damage or 0), last_damage=damage,
            damage_matches=s.damage_matches + int(damage is not None),
            total_bp=s.total_bp + (bp or 0), last_bp=bp,
            bp_matches=s.bp_matches + int(bp is not None)))
        bp_text = '未确认' if bp is None else f'+{bp:,}'
        damage_text = '未确认' if damage is None else f'{damage:,}'
        print(f'本局 BP：{bp_text}，伤害：{damage_text} | '
              f'挂机累计 BP：{self.state.total_bp:,}，伤害：{self.state.total_damage:,}')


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

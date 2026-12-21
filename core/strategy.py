# -*- coding: utf-8 -*-
"""细节设置与策略规则（按解包引擎的黑盒行为复刻）。

这里的每个归一化/映射函数都对应原版引擎里同名函数的行为：
- 进圈方式：原地等死/持续进圈/一~五阶段反跑 -> 反跑阶段 元组
- 进圈标点：毒圈边 / 毒圈中点（含别名归一）
- 资源回退：空包补点优先于强制补点（两者同时开 -> empty_only）
- 队伍模式：只有「普通模式 + 未组队」允许自选 单人/单双/单四，其余强制单四
- 拾取/经验/保留物品/跳伞/抬头看天/视角/区服/地图 等选择项
界面坐标为 1920×1080 虚拟坐标，与游戏客户区按比例换算。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import re
import tempfile

from core.task_plan import BEIJING

# ---------------------------------------------------------------------------
# 选项表（与原版 UI 下挂列表一致）
# ---------------------------------------------------------------------------
GAME_MODES = ('normal', 'competitive', 'arcade')
GAME_MODE_LABELS = {'normal': '普通模式', 'competitive': '竞技模式', 'arcade': '街机模式'}

CIRCLE_ENTRY_MODE_OPTIONS = ('原地等死', '持续进圈', '一阶段反跑', '二阶段反跑',
                             '三阶段反跑', '四阶段反跑', '五阶段反跑')
CIRCLE_TARGET_MODE_OPTIONS = ('毒圈边', '毒圈中点')
TEAM_PLAY_MODE_OPTIONS = ('单人模式', '单双模式', '单四模式')
TEAM_PLAY_MODE_DEFAULT = '单四模式'
PERSPECTIVE_OPTIONS = ('第一人称', '第三人称')
JUMP_MODE_LABELS = {'normal': '正常跳伞', 'high_glide': '高飘'}
PICKUP_MODE_OPTIONS = ('仅BP模式', '经验模式')
NO_EXPERIENCE_POINT_OPTIONS = ('使用BP点位继续', '返回大厅')
KEEP_ITEMS_OPTIONS = ('仅绷带', '绷带和急救包')
LOOK_AT_SKY_OPTIONS = ('否', '是')
REGION_OPTIONS = ('亚服', '东南亚', '欧服', '俄服', '韩服', '其他')

# 与原版引擎一致的常量
CIRCLE_ENTRY_MODE_TO_REVERSE_PHASES = {
    '持续进圈': (0,), '一阶段反跑': (1,), '二阶段反跑': (2,), '三阶段反跑': (3,),
    '四阶段反跑': (4,), '五阶段反跑': (5,), '原地等死': (-1,),
}
_CIRCLE_TARGET_MODE_ALIASES = {'圈边': '毒圈边', '边缘': '毒圈边', '圈中心': '毒圈中点',
                               '毒圈中心': '毒圈中点', '圆心': '毒圈中点'}
_CIRCLE_ENTRY_PHASE_RE = re.compile(r'^(?:第)?([1-5一二三四五])阶段反跑$')
_CIRCLE_ENTRY_PHASE_SUFFIX_RE = re.compile(r'^阶段([1-5一二三四五])反跑$')
_CN_TO_DIGIT = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5}

RESOURCE_FALLBACK_OFF = 'off'
RESOURCE_FALLBACK_EMPTY_ONLY = 'empty_only'
RESOURCE_FALLBACK_FORCE_NEXT = 'force_next'
RESOURCE_FALLBACK_LABELS = {RESOURCE_FALLBACK_OFF: '关闭', RESOURCE_FALLBACK_EMPTY_ONLY: '空包补点',
                            RESOURCE_FALLBACK_FORCE_NEXT: '强制补点'}

TEAM_PLAY_MODE_TO_ENGINE = {'单人模式': '单人', '单双模式': '单双', '单四模式': '单四',
                            '单人': '单人', '单双': '单双', '单四': '单四'}

# 原版 pre_start_click_points（1920×1080 虚拟客户区坐标）
PRE_START_CLICK_POINTS = {
    'mode_normal': (804, 106), 'mode_ranked': (949, 106), 'mode_arcade': (1094, 106),
    'normal_third_person': (153, 628), 'normal_first_person': (325, 628),
    'normal_solo_squad': (373, 683), 'normal_map_switch': (387, 732),
    'ranked_third_person': (154, 680), 'ranked_first_person': (327, 680),
    'ranked_solo_squad': (368, 735),
    'team_solo': (94, 679), 'team_duo': (229, 680), 'team_squad': (364, 679),
    'activity_center': (1704, 47), 'start_ready': (239, 966),
}

DEFAULT_STRATEGY_PATH = Path(__file__).resolve().parent.parent / 'strategy_settings.json'


# ---------------------------------------------------------------------------
# 归一化与映射（与原版黑盒真值表一致）
# ---------------------------------------------------------------------------
def normalize_circle_entry_mode(raw):
    """进圈方式归一；无法识别返回 None。"""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text in CIRCLE_ENTRY_MODE_TO_REVERSE_PHASES:
        return text
    match = _CIRCLE_ENTRY_PHASE_RE.match(text) or _CIRCLE_ENTRY_PHASE_SUFFIX_RE.match(text)
    if match:
        digit = match.group(1)
        digit = _CN_TO_DIGIT.get(digit, digit)
        return f'{["", "一", "二", "三", "四", "五"][int(digit)]}阶段反跑'
    return None


def normalize_circle_target_mode(raw):
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text in CIRCLE_TARGET_MODE_OPTIONS:
        return text
    return _CIRCLE_TARGET_MODE_ALIASES.get(text)


def circle_reverse_phases(entry_mode):
    """进圈方式 -> 允许反跑的阶段元组（原版 _circle_reverse_phases）。"""
    normalized = normalize_circle_entry_mode(entry_mode)
    if normalized is None:
        raise ValueError(f'未知进圈方式：{entry_mode!r}')
    return CIRCLE_ENTRY_MODE_TO_REVERSE_PHASES[normalized]


def resolve_resource_fallback_mode(empty_inventory_enabled, force_next_enabled):
    """空包补点优先：两者同时开启时返回 empty_only。"""
    if empty_inventory_enabled:
        return RESOURCE_FALLBACK_EMPTY_ONLY
    if force_next_enabled:
        return RESOURCE_FALLBACK_FORCE_NEXT
    return RESOURCE_FALLBACK_OFF


def normalize_team_play_mode(raw):
    """队伍模式归一：短名补全，无法识别回退 单四模式。"""
    if not isinstance(raw, str):
        return TEAM_PLAY_MODE_DEFAULT
    text = raw.strip()
    for alias, full in (('单人', '单人模式'), ('单双', '单双模式'), ('单四', '单四模式')):
        if text == alias:
            return full
    return text if text in TEAM_PLAY_MODE_OPTIONS else TEAM_PLAY_MODE_DEFAULT


def is_team_mode_forced_squad(normal, competitive):
    """非普通模式（竞技/街机）或竞技模式下强制单四。"""
    return (not normal) or competitive


def team_play_mode_locked(settings):
    """竞技/街机模式下队伍下拉锁定。"""
    return bool(settings.competitive_mode or settings.arcade_mode)


def resolve_team_mode(team_play_mode, competitive, party_mode, normal):
    """原版 _team_mode：仅「普通 + 未组队」允许自选，其余强制单四。"""
    raw = normalize_team_play_mode(team_play_mode)
    if normal and not competitive and not party_mode:
        return TEAM_PLAY_MODE_TO_ENGINE[raw]
    return '单四'


def normalize_jump_mode(raw):
    return raw if raw in JUMP_MODE_LABELS else 'normal'


def normalize_pickup_mode(raw):
    return raw if raw in PICKUP_MODE_OPTIONS else '仅BP模式'


def normalize_keep_items_mode(raw):
    return raw if raw in KEEP_ITEMS_OPTIONS else '仅绷带'


def normalize_no_experience_point_action(raw):
    return raw if raw in NO_EXPERIENCE_POINT_OPTIONS else '使用BP点位继续'


def resolve_point_type(edition, pickup_mode):
    """只有高级版（premium）+ 经验模式才使用经验点，否则一律 BP 点。"""
    return 'exp' if edition == 'premium' and pickup_mode == '经验模式' else 'bp'


def resolve_circle_entry_mode(edition, pickup_mode, saved_mode):
    """高级版 + 经验模式固定一阶段反跑；其余保留所选值。"""
    if edition == 'premium' and pickup_mode == '经验模式':
        return '一阶段反跑'
    return normalize_circle_entry_mode(saved_mode)


def game_mode_value(settings):
    """模式开关 -> 原版 pre_start_main_mode 取值（普通/竞技/无）。"""
    if settings.arcade_mode:
        return '无'
    if settings.competitive_mode:
        return '竞技'
    if settings.normal_mode:
        return '普通'
    return '普通'


def pre_start_clicks(settings):
    """生成大厅开局前要点击的坐标序列（标签, (x, y)），按原版顺序。"""
    clicks = []
    if settings.arcade_mode:
        clicks.append(('街机模式', PRE_START_CLICK_POINTS['mode_arcade']))
        return clicks
    if settings.competitive_mode:
        clicks.append(('竞技模式', PRE_START_CLICK_POINTS['mode_ranked']))
        clicks.append(('第一人称' if settings.perspective == '第一人称' else '第三人称',
                       PRE_START_CLICK_POINTS['ranked_first_person' if settings.perspective == '第一人称'
                                            else 'ranked_third_person']))
        clicks.append(('单四模式', PRE_START_CLICK_POINTS['ranked_solo_squad']))
        return clicks
    clicks.append(('普通模式', PRE_START_CLICK_POINTS['mode_normal']))
    if settings.perspective == '第一人称':
        clicks.append(('第一人称', PRE_START_CLICK_POINTS['normal_first_person']))
    else:
        clicks.append(('第三人称', PRE_START_CLICK_POINTS['normal_third_person']))
    forced = is_team_mode_forced_squad(settings.normal_mode, settings.competitive_mode) or settings.team_mode
    if forced:
        team = '单四'
    else:
        team = TEAM_PLAY_MODE_TO_ENGINE[normalize_team_play_mode(settings.team_play_mode)]
    point = {'单人': PRE_START_CLICK_POINTS['team_solo'], '单双': PRE_START_CLICK_POINTS['team_duo'],
             '单四': PRE_START_CLICK_POINTS['team_squad']}[team]
    clicks.append((team + '模式', point))
    clicks.append(('地图切换', PRE_START_CLICK_POINTS['normal_map_switch']))
    return clicks


def choose_next_point(points, executed_ids, current_xy, fallback_mode, *, inventory_empty=False):
    """资源点回退选择：返回下一个要去的未执行点位（离当前位置最近），无则 None。

    - off          : 不补点
    - empty_only   : 仅当 inventory_empty=True 时补点
    - force_next   : 不检查背包，总是补点
    """
    if fallback_mode == RESOURCE_FALLBACK_OFF:
        return None
    if fallback_mode == RESOURCE_FALLBACK_EMPTY_ONLY and not inventory_empty:
        return None
    if fallback_mode not in (RESOURCE_FALLBACK_EMPTY_ONLY, RESOURCE_FALLBACK_FORCE_NEXT):
        return None
    executed = set(executed_ids or ())
    candidates = [p for p in points if p.get('id') not in executed]
    if not candidates:
        return None
    cx, cy = current_xy if current_xy else (0, 0)
    return min(candidates, key=lambda p: (p['x'] - cx) ** 2 + (p['y'] - cy) ** 2)


# ---------------------------------------------------------------------------
# 设置数据类 + 持久化
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StrategySettings:
    # 模式开关（与原版一致三选一，默认普通）
    arcade_mode: bool = False
    competitive_mode: bool = False
    normal_mode: bool = True
    # 高级功能
    daily_supply: bool = True
    daily_supply_time: str = '09:00'
    empty_inventory_fallback: bool = True
    force_resource_fallback: bool = False
    team_mode: bool = False
    team_is_leader: bool = False
    # 地图与策略
    region: str = '亚服'
    map_name: str = '艾伦格'
    perspective: str = '第三人称'
    look_at_sky: str = '否'
    jump_mode: str = 'normal'
    pickup_mode: str = '仅BP模式'
    no_experience_point_action: str = '使用BP点位继续'
    keep_items_mode: str = '仅绷带'
    damage_mode: str = '否'
    circle_entry_mode: str = '四阶段反跑'
    circle_target_mode: str = '毒圈边'
    team_play_mode: str = TEAM_PLAY_MODE_DEFAULT
    secondary_password: str = ''
    # 跑圈循环（原版 circle_loop_enabled 默认开）与资源点连走（默认关闭，开启后空包/强制补点才生效）
    circle_loop: bool = True
    resource_walk: bool = False

    def validate(self):
        modes = [self.arcade_mode, self.competitive_mode, self.normal_mode]
        if any(type(m) is not bool for m in modes) or sum(bool(m) for m in modes) != 1:
            raise ValueError('模式开关必须且只能开启一个（普通/竞技/街机）')
        for name in ('daily_supply', 'empty_inventory_fallback', 'force_resource_fallback',
                     'team_mode', 'team_is_leader', 'circle_loop', 'resource_walk'):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f'{name} 必须为布尔值')
        if not isinstance(self.daily_supply_time, str) or not re.fullmatch(
                r'(?:[01][0-9]|2[0-3]):[0-5][0-9]', self.daily_supply_time):
            raise ValueError('每日补给时间须为 HH:MM')
        if self.region not in REGION_OPTIONS:
            raise ValueError('区服无效')
        if self.perspective not in PERSPECTIVE_OPTIONS:
            raise ValueError('人称选择无效')
        if self.look_at_sky not in LOOK_AT_SKY_OPTIONS:
            raise ValueError('抬头看天取值无效')
        if self.jump_mode not in JUMP_MODE_LABELS:
            raise ValueError('跳伞模式无效')
        if self.pickup_mode not in PICKUP_MODE_OPTIONS:
            raise ValueError('拾取模式无效')
        if self.no_experience_point_action not in NO_EXPERIENCE_POINT_OPTIONS:
            raise ValueError('无经验点动作无效')
        if self.keep_items_mode not in KEEP_ITEMS_OPTIONS:
            raise ValueError('保留物品模式无效')
        if self.damage_mode not in LOOK_AT_SKY_OPTIONS:
            raise ValueError('打伤害取值无效')
        if self.circle_entry_mode not in CIRCLE_ENTRY_MODE_OPTIONS:
            raise ValueError('进圈方式无效')
        if self.circle_target_mode not in CIRCLE_TARGET_MODE_OPTIONS:
            raise ValueError('进圈标点无效')
        if self.team_play_mode not in TEAM_PLAY_MODE_OPTIONS:
            raise ValueError('队伍选择无效')
        if not isinstance(self.secondary_password, str) or len(self.secondary_password) > 12 \
                or any(ch.isspace() for ch in self.secondary_password):
            raise ValueError('二级密码须为不含空白的字符串（最多 12 位）')
        return self

    @property
    def mode_label(self):
        for name in GAME_MODES:
            if getattr(self, f'{name}_mode'):
                return GAME_MODE_LABELS[name]
        return GAME_MODE_LABELS['normal']

    @property
    def resource_fallback_mode(self):
        return resolve_resource_fallback_mode(self.empty_inventory_fallback, self.force_resource_fallback)

    @property
    def point_type(self):
        return resolve_point_type('standard', self.pickup_mode)

    def switcher(self, field, value):
        """返回一个改了某个字段的新设置（模式字段互斥切换）。"""
        if field in ('arcade_mode', 'competitive_mode', 'normal_mode'):
            if value:
                return replace(self, arcade_mode=field == 'arcade_mode',
                               competitive_mode=field == 'competitive_mode',
                               normal_mode=field == 'normal_mode')
            return self
        return replace(self, **{field: value})


def default_settings():
    return StrategySettings()


def load_strategy(path=DEFAULT_STRATEGY_PATH):
    """读取明细设置；缺失或损坏时回退默认值（不阻断界面启动）。"""
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            raise ValueError('配置应为 JSON 对象')
        clean = {k: v for k, v in data.items() if k in StrategySettings.__dataclass_fields__}
        return StrategySettings(**clean).validate()
    except (OSError, ValueError, TypeError):
        return StrategySettings()


def save_strategy(settings, path=DEFAULT_STRATEGY_PATH):
    settings.validate()
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.strategy-', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(asdict(settings), stream, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)

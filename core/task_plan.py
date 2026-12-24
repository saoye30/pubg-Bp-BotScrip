"""定时与点位方案。只读取模板的 JSON 数据，不加载客户端代码或路线动作。"""
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile

from config import Config

BEIJING = timezone(timedelta(hours=8))
MAP_CODES = {'艾伦格': 'alg', '米拉玛': 'mlm', '荣都': 'rd', '萨诺': 'sn', '泰戈': 'tg', '维寒迪': 'whd'}
MAP_NAMES = {code: name for name, code in MAP_CODES.items()}
MAP_COUNTS = {'艾伦格': {'exp': 5, 'bp': 16}, '米拉玛': {'exp': 8, 'bp': 7},
              '荣都': {'exp': 8, 'bp': 16}, '萨诺': {'exp': 2},
              '泰戈': {'exp': 15, 'bp': 11}, '维寒迪': {'bp': 8}}
POINT_LABELS = {'bp': '资源', 'house': '房区', 'toilet': '厕所'}
MAP_SIZE = 1080
OFFSET_X = (1920 - MAP_SIZE) // 2
PLAN_PATH = Config.ROOT_DIR / 'task_plan.json'

def discover_reference(root=Config.ROOT_DIR):
    """Find the local unpacked data by its neutral marker files, not its product name."""
    root = Path(root)
    candidates = [root / '_unpacked']
    try:
        candidates.extend(child / '_unpacked' for child in root.iterdir() if child.is_dir())
    except OSError:
        return root / '_unpacked'
    for candidate in candidates:
        if ((candidate / 'launcher_extracted' / 'dianwei.json').is_file()
                and (candidate / 'files' / '定时调度' / 'config.json').is_file()):
            return candidate
    return root / '_unpacked'

REFERENCE = discover_reference()
EXTRA_LIBRARY = Config.ROOT_DIR / '战斗鸡-复刻版' / 'client' / 'points_library.json'


def _read(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict):
        raise ValueError('配置应为 JSON 对象')
    return data


def _number(value):
    if type(value) is int or (isinstance(value, str) and re.fullmatch(r'[0-9]{1,8}', value)):
        return int(value)
    raise ValueError('点位编号、坐标和优先级必须为整数')


def _valid_route_step(step):
    if (not isinstance(step, list) or len(step) < 2 or type(step[0]) not in (int, float)
            or not math.isfinite(step[0]) or not 1 <= step[0] <= 10):
        return False
    for value in step[1:]:
        if type(value) in (int, float):
            if not math.isfinite(value):
                return False
        elif isinstance(value, str):
            continue
        elif isinstance(value, list):
            if step[0] != 10 or any(
                    not isinstance(event, list) or len(event) != 3
                    or type(event[0]) not in (int, float) or not math.isfinite(event[0])
                    or event[1] not in ('w', 'a', 's', 'd') or event[2] not in ('p', 'r')
                    for event in value):
                return False
        else:
            return False
    return True


def clean_points(rows):
    if not isinstance(rows, list):
        raise ValueError('points 应为列表')
    result, seen = [], set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('点位格式错误')
        name, kind = row['map'], row['point_type']
        if isinstance(name, str):
            name = MAP_NAMES.get(name.strip().lower(), name.strip())
        if not isinstance(name, str) or name not in MAP_COUNTS or kind not in ('exp', *POINT_LABELS):
            raise ValueError('地图或点位类型无效')
        ident, x, y = map(_number, (row['point_id'], row['x'], row['y']))
        key = name, 'exp' if kind == 'exp' else 'target', ident
        if key in seen or not (0 <= x - OFFSET_X < MAP_SIZE and 0 <= y < MAP_SIZE):
            raise ValueError(f'{name} #{ident} 编号重复或坐标超出地图')
        seen.add(key)
        priority = _number(row.get('priority', 0))
        raw = row.get('resource_path_raw')
        if raw is not None:
            try:
                path = json.loads(raw) if isinstance(raw, str) else raw
            except (json.JSONDecodeError, TypeError) as exc:
                raise ValueError('resource_path_raw 不是有效 JSON') from exc
            valid_steps = (isinstance(path, list) and len(path) == 7
                           and isinstance(path[4], list) and bool(path[4])
                           and all(_valid_route_step(step) for step in path[4]))
            if (not valid_steps or path[:2] != [x, y]
                    or any(type(value) is not int for value in path[:4])
                    or any(type(value) is not int for value in path[5:7])
                    or not all(0 <= path[index] < 1920 for index in (0, 2, 5))
                    or not all(0 <= path[index] < 1080 for index in (1, 3, 6))):
                raise ValueError('resource_path_raw 路线数据无效')
        result.append(dict(map=name, point_type=kind, point_id=ident, x=x, y=y,
                           priority=priority, resource_path_raw=raw))
    return result


def validate_reference(rows):
    points = clean_points(rows)
    if len(points) != 96:
        raise ValueError('参考点位总数不是 96')
    expected = {(name, kind): count for name, kinds in MAP_COUNTS.items()
                for kind, count in kinds.items()}
    actual = {(name, kind): sum(p['map'] == name and p['point_type'] == kind for p in points)
              for name, kinds in MAP_COUNTS.items() for kind in kinds}
    if actual != expected or set((p['map'], p['point_type']) for p in points) != set(expected):
        raise ValueError('参考地图或 BP / 经验源数据数量与模板不符')
    for key, count in expected.items():
        rows_for_group = [p for p in points if (p['map'], p['point_type']) == key]
        if (len({p['point_id'] for p in rows_for_group}) != count
                or any(not p['resource_path_raw'] for p in rows_for_group)):
            raise ValueError(f'{key[0]} {key[1]} 点位编号或路线缺失')
    return points


def profiles(points):
    """保留旧计划的分组键；只有明确标注的资源、房区、厕所坐标可运行。"""
    groups = {f'{name} · BP': [] for name in MAP_CODES}
    seen = set()
    for p in points:
        kind = p['point_type']
        key = p['map'], p['x'], p['y']
        if kind not in POINT_LABELS or key in seen:
            continue
        seen.add(key)
        group = p['map'] + ' · BP'
        groups[group].append(dict(
            id=p['point_id'], name=f"{p['map']} · {POINT_LABELS[kind]} #{p['point_id']}",
            kind=kind, priority=p['priority'], x=p['x'] - OFFSET_X, y=p['y']))
    return groups


def apply_profile(bot, points, profile):
    bot.target_points = profiles(points)[profile]
    bot.initial_target_coords = bot.best_jump_point_coords = bot.current_target_id = None
    bot.has_marked_this_match = False
    bot.is_waiting_for_jump = False
    bot.MAP_SIZE = bot.ref_width = bot.ref_height = MAP_SIZE


def preview(profile, targets, root=None):
    """原始 ai / guo 图层只作预览，不把黑白掩码当成游戏截图。"""
    from PIL import Image, ImageDraw, ImageFilter
    from PIL.BmpImagePlugin import BmpImageFile
    root = root or REFERENCE
    canvas = Image.new('RGB', (MAP_SIZE, MAP_SIZE), '#0e1b2e')
    code = MAP_CODES.get(profile.split(' · ')[0])
    if code:
        for suffix, color in [('ai', '#536b86'), ('guo', '#72dbc7')]:
            path = root / 'client_files' / 'images' / f'{code}-{suffix}.bmp'
            try:
                # 只用 BMP 解码器，避免第三方 Image.open 补丁在坏图时尝试安装 HEIF 插件。
                with BmpImageFile(path) as image:
                    if image.size != canvas.size:
                        continue
                    layer = image.convert('L')
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                continue
            if suffix == 'guo':
                layer = layer.filter(ImageFilter.MaxFilter(5))
            canvas.paste(color, (0, 0, MAP_SIZE, MAP_SIZE), layer)
    draw = ImageDraw.Draw(canvas)
    for pos in range(0, MAP_SIZE, MAP_SIZE//8):
        draw.line((pos, 0, pos, MAP_SIZE), '#283c54', 2)
        draw.line((0, pos, MAP_SIZE, pos), '#283c54', 2)
    for p in targets:
        x, y = p['x'], p['y']
        color = {'house': '#55bcff', 'toilet': '#ef8eff'}.get(p.get('kind'), '#ffc767')
        draw.ellipse((x-15, y-15, x+15, y+15), fill=color, outline='#071221', width=4)
    return canvas.resize((324, 324), Image.Resampling.LANCZOS)


@dataclass(frozen=True)
class TaskPlan:
    enabled: bool = False
    fireEnabled: bool = False
    fireIntervalSec: float = 1.0
    start: str = '15:00'
    stop: str = '12:00'
    graceMinutes: int = 45
    profile: str = '艾伦格 · BP'
    last_start: str = ''
    last_stop: str = ''

    @property
    def map_name(self):
        return self.profile.split(' · ')[0]

    def validate(self, groups):
        if type(self.fireEnabled) is not bool or type(self.fireIntervalSec) not in (float, int) or not .1 <= self.fireIntervalSec <= 30:
            raise ValueError('落地左键间隔须为 0.1 至 30 秒')
        if type(self.enabled) is not bool or type(self.graceMinutes) is not int or not 0 <= self.graceMinutes <= 180:
            raise ValueError('局末等待须为 0 至 180 分钟的整数')
        if self.start == self.stop or not all(isinstance(t, str) and re.fullmatch(r'(?:[01][0-9]|2[0-3]):[0-5][0-9]', t)
                                              for t in (self.start, self.stop)):
            raise ValueError('请用 HH:MM 填写两个不同的有效时间')
        if self.profile not in groups:
            raise ValueError('所选点位组不存在，请重新选择')
        return self

    def due(self, now, previous=None):
        """开始不补跑；在控制台运行期间跨过停止时间（如睡眠唤醒）仍处理停止。"""
        if not self.enabled:
            return None
        local = now.astimezone(BEIJING)
        day = local.date().isoformat()
        clock = local.strftime('%H:%M')
        stop_at = datetime.fromisoformat(f'{day}T{self.stop}').replace(tzinfo=BEIJING)
        if stop_at > local:
            stop_at -= timedelta(days=1)
        stop_day = stop_at.date().isoformat()
        if self.last_stop != stop_day and (clock == self.stop or (previous and previous < stop_at <= local)):
            return 'stop', replace(self, last_stop=stop_day)
        if clock == self.start and self.last_start != day:
            return 'start', replace(self, last_start=day)
        return None


def _read_library(root):
    # 预览图层不参与点位校验，不能因一张图损坏丢掉全部地图。
    library = _read(root / 'launcher_extracted' / 'dianwei.json')
    points = validate_reference(library['points'])
    if library.get('count', len(points)) != len(points):
        raise ValueError('点位数量不符')
    return points


def merge_landmarks(points, path):
    """仅导入房区、厕所的首对地图坐标，不读取后续动作，不将经验点直接当作房区。"""
    try:
        rows = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return points
    if not isinstance(rows, list):
        return points
    result = list(points)
    seen = {(p['map'], p['x'], p['y']) for p in points if p['point_type'] in POINT_LABELS}
    used_ids = {(p['map'], p['point_id']) for p in points}
    for row in rows:
        if not isinstance(row, dict) or row.get('是否伤害', False) is not False:
            continue
        name, box = row.get('地图'), row.get('资源点位')
        if not isinstance(name, str) or name not in MAP_CODES or not isinstance(box, list) or len(box) < 2:
            continue
        label = row.get('资源类型')
        if label in (name + '房区', name + '房区新'):
            kind = 'house'
        elif label == name + '厕所':
            kind = 'toilet'
        else:
            continue
        try:
            x, y = _number(box[0]), _number(box[1])
        except ValueError:
            continue
        if not (0 <= x - OFFSET_X < MAP_SIZE and 0 <= y < MAP_SIZE) or (name, x, y) in seen:
            continue
        # 用坐标而非文件顺序生成稳定编号，避开旧计划中的自定义编号。
        ident = 10000 + y * MAP_SIZE + x - OFFSET_X
        while (name, ident) in used_ids:
            ident += 1
        used_ids.add((name, ident))
        seen.add((name, x, y))
        result.append(dict(map=name, point_type=kind, point_id=ident, x=x, y=y,
                           priority=10, resource_path_raw=None))
    return result


def read_template(root=None, include_extra=False):
    root = root or REFERENCE
    settings = _read(root / 'files' / '定时调度' / 'config.json')
    points = _read_library(root)
    if include_extra:
        points = merge_landmarks(points, EXTRA_LIBRARY)
    # 导入只填时间和点位，绝不沿用第三方的自动运行开关。
    plan = TaskPlan(start=settings['start'], stop=settings['stop'], graceMinutes=settings['graceMinutes'],
                    fireIntervalSec=settings.get('fireIntervalSec', 1))
    return plan.validate(profiles(points)), points


def _reference_or_default():
    try:
        return read_template(REFERENCE)
    except (OSError, ValueError, TypeError, KeyError):
        # Missing/corrupt optional reference files must never prevent the dashboard opening.
        return TaskPlan(), []


def _restore_library(points):
    """补齐旧缓存缺少的整张 BP 地图及匹配路线；不改写已有地图的点位。"""
    present = {p['map'] for p in points if p['point_type'] == 'bp'}
    missing = {name for name, kinds in MAP_COUNTS.items() if kinds.get('bp')} - present
    if not missing and all(p['resource_path_raw'] is not None or p['point_type'] in ('house', 'toilet')
                           for p in points):
        return points
    try:
        reference = _read_library(REFERENCE)
    except (OSError, ValueError, KeyError, TypeError):
        return points
    if not points:
        return reference

    def key(p):
        return p['map'], p['point_type'], p['point_id'], p['x'], p['y']

    points.extend(p for p in reference if p['point_type'] == 'bp' and p['map'] in missing)
    routes = {key(p): p['resource_path_raw'] for p in reference}
    for point in points:
        if point['resource_path_raw'] is None:
            point['resource_path_raw'] = routes.get(key(point))
    return points


def load_plan(path=None, *, extra_library=None):
    # 手动指定的独立计划不隐式混入本机点库；控制台默认自动合并。
    if path is None:
        path = PLAN_PATH
        if extra_library is None:
            extra_library = EXTRA_LIBRARY
    plan, points = _load_saved_plan(path)
    if extra_library is not None:
        points = merge_landmarks(points, extra_library)
    return plan, points


def _load_saved_plan(path):
    try:
        data = _read(path)
    except (OSError, ValueError, TypeError):
        return _reference_or_default()
    try:
        points = _restore_library(clean_points(data.pop('points', [])))
        groups = profiles(points)
        plan = TaskPlan(**data)
        if plan.profile not in groups:
            # Drop the removed legacy built-in map while keeping the user's schedule/fire settings.
            plan = replace(plan, profile='艾伦格 · BP')
        return plan.validate(groups), points
    except (ValueError, TypeError, KeyError):
        # 不让损坏配置阻止 UI 启动；优先重建官方点位，时间表回到安全默认值。
        if REFERENCE.is_dir():
            return _reference_or_default()
        return TaskPlan(), []


def save_plan(plan, points, path=PLAN_PATH):
    points = clean_points(points)
    plan.validate(profiles(points))
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.plan-', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(dict(asdict(plan), points=points), stream, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)

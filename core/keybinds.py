"""键位绑定：逻辑动作 → pydirectinput 键名，可在控制台修改并持久化到 keybinds.json。

键名使用 pydirectinput.KEYBOARD_MAPPING 里的名称（w/a/s/d/shift/ctrl/space/tab/
esc/f1..f12/up/down/left/right ...），大小写不敏感。
"""
import json
import os
import tempfile

from pydirectinput import KEYBOARD_MAPPING

from config import Config

# (逻辑名, 控制台显示名, 默认键)
ACTIONS = [
    ("move_forward", "前进", "w"),
    ("move_back", "后退", "s"),
    ("move_left", "左移", "a"),
    ("move_right", "右移", "d"),
    ("sprint", "冲刺", "shift"),
    ("walk", "静步", "ctrl"),
    ("jump", "跳跃 / 翻越", "space"),
    ("crouch", "蹲下", "c"),
    ("interact", "交互 / 开门 / 拾取", "f"),
    ("map", "打开地图", "m"),
    ("minimap", "小地图按键", "n"),
    ("perspective", "切换视角", "v"),
    ("inventory", "背包 / 附近物品", "tab"),
    ("confirm", "确认", "enter"),
    ("cancel", "取消 / 关闭界面", "esc"),
    ("remove_mark", "删除标点", "delete"),
    ("primary", "主武器 1", "1"),
    ("secondary", "主武器 2", "2"),
    ("reload", "换弹", "r"),
]

DEFAULTS = {name: default for name, _label, default in ACTIONS}
LABELS = {name: label for name, label, _default in ACTIONS}
# 代码里历史写法是默认键名（'w' / 'm' / 'esc' ...），借此反查逻辑动作用于重绑定
ACTION_BY_DEFAULT = {default: name for name, _label, default in ACTIONS}

_ALIASES = {
    "escape": "esc",
    "return": "enter",
    "control": "ctrl",
    "controlleft": "ctrl",
    "controlright": "ctrl",
    "shiftleft": "shift",
    "shiftright": "shift",
    "altleft": "alt",
    "altright": "alt",
}


def normalize(value):
    """把控制台输入整理成 pydirectinput 认识的小写键名。"""
    text = str(value).strip().lower()
    return _ALIASES.get(text, text)


def validate(bindings, *, allow_missing=True):
    """校验并补全键位；不合法时抛 ValueError（带中文说明）。"""
    if not isinstance(bindings, dict):
        raise ValueError("键位配置必须是 JSON 对象")
    result = dict(DEFAULTS) if allow_missing else {}
    for name, label, _default in ACTIONS:
        if name not in bindings:
            if allow_missing:
                continue
            raise ValueError(f"缺少“{label}”的键位设置")
        key = normalize(bindings[name])
        if key not in KEYBOARD_MAPPING:
            raise ValueError(f"“{label}”的键位 {bindings[name]!r} 无法识别，请填写如 w / shift / space 这样的键名")
        result[name] = key
    seen = {}
    for name, label, _default in ACTIONS:
        key = result[name]
        if key in seen:
            raise ValueError(f"“{LABELS[seen[key]]}”和“{label}”不能同时绑定到 {key}")
        seen[key] = name
    return result


def resolve(key, bindings=None):
    """把内部默认键名映射成当前绑定的实际键名；非可配置键原样返回。"""
    action = ACTION_BY_DEFAULT.get(str(key).lower())
    if not action:
        return key
    if not bindings:
        return key
    return bindings.get(action, key)


def path():
    return getattr(Config, "KEYBINDS_PATH", None) or os.path.join(Config.ROOT_DIR, "keybinds.json")


def load(file_path=None):
    """读取键位文件；不存在或损坏时回退默认值。"""
    target = file_path or path()
    try:
        with open(target, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return validate(data)
    except FileNotFoundError:
        return dict(DEFAULTS)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"⚠️ 键位文件读取失败，已使用默认键位：{exc}")
        return dict(DEFAULTS)


def save(bindings, file_path=None):
    """校验后原子写入 JSON，返回规范化后的键位。"""
    clean = validate(bindings, allow_missing=False)
    target = file_path or path()
    directory = os.path.dirname(os.path.abspath(target)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="keybinds.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(clean, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp, target)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return clean

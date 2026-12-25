# -*- coding: utf-8 -*-
"""高级版「打伤害」流程（按原版 ops.damage 的常量与阶段复刻）。

- 识别模型：models/v26.onnx（Ultralytics YOLO26s，2 类 head/body，320×320，FP16/FP32 输入均可）。
  输出 [1, 300, 6]：每行 [x1, y1, x2, y2, conf, cls]（cls: 0=head, 1=body，已内嵌 NMS）。
- 选靶：优先近处人物，优先锁该人物的头；没有头时打躯干（瞄准点 = 躯干中心偏下 0.5 框高处）。
- 开火：准星进入目标框的 FIRE_READY_RADIUS（20px）内才点射，点射间隔 0.3s，每 15 发换弹。
- 安全：暂停/停止/失去焦点/鼠标可见（背包、地图打开）不操作；
  每 0.5s 才扫描一次，发现目标后完成整套点射再回到空档。
常量来自原版 build_default_config() 的 damage_* 默认值：
confidence 0.6, nms_iou 0.6, scan_interval 0.5, shot_interval 0.3, weapon_delay 1.0,
reload_timeout 7.0, weapon_slot1/2 ROI, first_person ROI (702,970,44,58)。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from pathlib import Path

import cv2
import numpy as np

from core import humanize
from core.ground import nearest_group

CLASS_HEAD = 0
CLASS_BODY = 1
BODY_AIM_OFFSET = 0.5
FIRE_READY_RADIUS = 20.0
HEAD_FALLBACK_FRAMES = 2
POST_MOVE_REACQUIRE_RADIUS = 160.0

INPUT_SIZE = 320
CONF_THRESHOLD = 0.6
NMS_IOU = 0.6
SCAN_INTERVAL = 0.5
MAX_FRAME_AGE = 0.32
SHOT_INTERVAL = 0.3
RELOAD_TIMEOUT = 7.0
RELOAD_EVERY = 15
# 安全空档检查：武器位/第一人称模板（仅作为配置参考，运行时用模板判断）
WEAPON_SLOT1_ROI = (1326, 90, 42, 41)
WEAPON_SLOT2_ROI = (1326, 316, 42, 39)
FIRST_PERSON_ROI = (702, 970, 44, 58)


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int

    @property
    def center(self):
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0

    @property
    def width(self):
        return self.x2 - self.x1

    @property
    def height(self):
        return self.y2 - self.y1


def parse_yolo_output(output, *, frame_w=1920, frame_h=1080, input_size=INPUT_SIZE,
                      conf_threshold=CONF_THRESHOLD, classes=(CLASS_HEAD, CLASS_BODY)):
    """把模型输出（[1,N,6] 或 [N,6]）映射回 1920×1080 虚拟客户区坐标。"""
    arr = np.asarray(output, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[1] < 6:
        return []
    detections = []
    sx, sy = frame_w / float(input_size), frame_h / float(input_size)
    for row in arr:
        x1, y1, x2, y2, conf, cls = (float(v) for v in row[:6])
        if conf < conf_threshold or int(round(cls)) not in classes:
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append(Detection(max(0.0, x1 * sx), max(0.0, y1 * sy),
                                    min(frame_w, x2 * sx), min(frame_h, y2 * sy),
                                    conf, int(round(cls))))
    return dedupe(detections, NMS_IOU)


def _iou(a, b):
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0 else 0.0


def dedupe(detections, iou_threshold=NMS_IOU):
    """同一目标的重复框合并：置信度高者保留，同类别且 IoU 超阈值丢弃。"""
    ordered = sorted(detections, key=lambda d: -d.conf)
    kept = []
    for det in ordered:
        if any(det.cls == other.cls and _iou(det, other) > iou_threshold for other in kept):
            continue
        kept.append(det)
    return kept


def aim_point(det, frame_h=1080):
    """瞄准点：头（框中心）或躯干（水平中心，纵向 0.5 框高）。"""
    if det.cls == CLASS_HEAD:
        return det.center
    return (det.x1 + det.x2) / 2.0, det.y1 + BODY_AIM_OFFSET * (det.y2 - det.y1)


def select_target(detections, center=None, frame_w=1920, frame_h=1080, previous=None, *,
                  head_frames=0):
    """先选近处人物，再在同距离候选里优先头部、已跟踪目标和准星附近目标。"""
    if not detections:
        return None
    cx, cy = center if center else (frame_w / 2.0, frame_h / 2.0)
    bodies = nearest_group([d for d in detections if d.cls == CLASS_BODY], lambda d: d.height)
    heads = [d for d in detections if d.cls == CLASS_HEAD]
    if bodies:
        # 头框可能在躯干上方或与上沿重叠，不能让远处独立的头框抢走近处人物。
        heads = [head for head in heads if any(
            body.x1 <= head.center[0] <= body.x2
            and body.y1 - head.height <= head.center[1] <= body.y1 + .35 * body.height
            for body in bodies)]
    else:
        heads = nearest_group(heads, lambda d: d.height)
    candidates = heads or bodies

    if previous is not None:
        point = aim_point(previous, frame_h)
        tracked = [d for d in candidates if d.cls == previous.cls
                   and math.dist(aim_point(d, frame_h), point) <= POST_MOVE_REACQUIRE_RADIUS]
        if tracked:
            return max(tracked, key=lambda d: d.conf)

    def score(det):
        return math.dist(aim_point(det, frame_h), (cx, cy)) - det.conf * 10.0

    return min(candidates, key=score, default=None)


class OnnxHeadBodyDetector:
    """用 models/v26.onnx 做 head/body 检测；延迟加载会话。"""

    def __init__(self, model_path):
        self.model_path = str(model_path)
        self._session = None
        self._input_name = None

    def _session_or_load(self):
        if self._session is None:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(self.model_path, sess_options=opts,
                                                 providers=['CPUExecutionProvider'])
            self._input_name = self._session.get_inputs()[0].name
        return self._session

    def detect(self, frame, *, frame_w=1920, frame_h=1080, conf=CONF_THRESHOLD):
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return []
        session = self._session_or_load()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        blob = resized.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        # 区分「没有人」与推理失败；后者交给训练观察器降级或由正式局跳过本轮。
        outputs = session.run(None, {self._input_name: blob})
        if not outputs:
            raise RuntimeError('人物模型未返回推理结果')
        return parse_yolo_output(outputs[0], frame_w=frame_w, frame_h=frame_h, conf_threshold=conf)


class DamageRunner:
    """打伤害入口：在地面阶段按间隔扫描，锁定目标后瞄准/点射。"""

    def __init__(self, bot, detector=None, *, scan_interval=SCAN_INTERVAL,
                 shot_interval=SHOT_INTERVAL, ready_radius=FIRE_READY_RADIUS):
        self.bot = bot
        self.detector = detector
        self.scan_interval = scan_interval
        self.shot_interval = shot_interval
        self.ready_radius = ready_radius
        self.next_scan = 0.0
        self.next_shot = 0.0
        self.shots = 0
        self.target = None
        self.head_frames = 0
        self.last_attack = 0.0
        self.discard_frame = False

    def enabled(self):
        strategy = getattr(self.bot, 'strategy', None)
        return strategy is not None and getattr(strategy, 'damage_mode', '否') == '是'

    def _stopped(self):
        return bool(self.bot.check_interrupt())

    def _detector(self):
        if self.detector is None:
            from config import Config
            self.detector = OnnxHeadBodyDetector(getattr(Config, 'DAMAGE_MODEL_PATH',
                                                         Path(__file__).resolve().parent.parent / 'models' / 'v26.onnx'))
        return self.detector

    def tick(self, now=None, frame=None):
        """地面主循环调用；返回 True 表示本帧对对局进行了（移动/开火）操作。"""
        now = time.monotonic() if now is None else now
        self.discard_frame = False
        if not self.enabled() or now < self.next_scan or self._stopped():
            return False
        self.next_scan = now + self.scan_interval
        if self.bot._ground_input_allowed() is False or self.bot.is_paused:
            return False
        from logic.solo import cursor_visible
        if cursor_visible():
            return False
        generation = getattr(self.bot, '_pause_generation', 0)
        if frame is None:
            frame, _ = self.bot.capture_game_screen()
        if frame is None:
            return False
        detections = self._detector().detect(frame)
        # 推理期间可能已失焦、进菜单，或经历了一次暂停再恢复。旧帧不补发输入。
        with self.bot._input_lock:
            finished = time.monotonic()
            if (not 0 <= finished - now <= MAX_FRAME_AGE or self._stopped()
                    or generation != getattr(self.bot, '_pause_generation', 0)
                    or not self.bot._ground_input_allowed() or cursor_visible()):
                self.target = None
                self.head_frames = 0
                self.discard_frame = True
                self.next_scan = finished + self.scan_interval
                return False
            return self._engage(frame, detections, finished)

    def _engage(self, frame, detections, now):
        cx, cy = frame.shape[1] / 2.0, frame.shape[0] / 2.0
        target = select_target(detections, (cx, cy), frame.shape[1], frame.shape[0],
                               previous=self.target, head_frames=self.head_frames)
        if target is None:
            self.target = None
            self.head_frames = 0
            return False
        self.target = target
        if target.cls == CLASS_HEAD:
            self.head_frames = min(2, self.head_frames + 1)
        else:
            self.head_frames = 0
        ax, ay = aim_point(target, frame.shape[0])
        dx, dy = ax - cx, ay - cy
        if math.hypot(dx, dy) > self.ready_radius:
            step_x = int(max(-120, min(120, dx * 0.45)))
            step_y = int(max(-75, min(75, dy * 0.45)))
            if step_x or step_y:
                self.bot.rotate_mouse_raw(step_x, step_y)
                self.last_attack = time.monotonic()
                return True
            return False
        if now < self.next_shot:
            return True
        if self.shots and self.shots % RELOAD_EVERY == 0:
            self.bot.human_key_tap('r')
            self.shots = 0
            self.next_shot = now + RELOAD_TIMEOUT
            return True
        if self.bot.human_click(move=False) is False:
            return False
        self.shots += 1
        self.next_shot = now + self.shot_interval
        self.last_attack = time.monotonic()
        return True

    def reset(self):
        self.discard_frame = False
        self.last_attack = 0.0
        self.target = None
        self.head_frames = 0
        self.shots = 0
        self.next_shot = 0.0
        self.next_scan = 0.0

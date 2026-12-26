"""可选的只读声画观察器。只返回线索和人物框，不持有或调用键鼠控制器。"""
from dataclasses import dataclass
from pathlib import Path
import threading
import time

import numpy as np

MODELS = Path(__file__).resolve().parents[1] / 'models'
TRAINING_MAX_AGE = .32  # 与地面线程的同步帧时限一致，含采集后的等待时间。
SAMPLES = 15600  # YAMNet: 0.975 s at 16 kHz
SIDES = ('左', '中', '右')
YAMNET_FOOTSTEPS = 48  # Walk, footsteps
YAMNET_GUNFIRE = (421, 422, 423)  # Gunshot/gunfire, Machine gun, Fusillade


@dataclass(frozen=True)
class Cue:
    at: float
    name: str
    side: str


def classify_stereo(pcm, scores, now):
    """对已分类事件，仅估计能量偏向；双声道等强不等于声音在前方。"""
    if pcm.shape != (SAMPLES, 2) or not np.isfinite(pcm).all():
        return None
    power = np.mean(pcm ** 2, axis=0)
    if max(power) < 1e-8:
        return None
    steps = scores[YAMNET_FOOTSTEPS]
    shots = max(scores[i] for i in YAMNET_GUNFIRE)
    if max(steps, shots) < .25:
        return None
    db = 10 * np.log10((power[1]+1e-12)/(power[0]+1e-12))
    side = '右' if db >= 3 else '左' if db <= -3 else '不明'
    return Cue(now, '疑似枪声' if shots >= steps else '疑似脚步', side)


def _training_frame_fresh(at):
    return 0 <= time.monotonic() - at <= TRAINING_MAX_AGE


def sector(x):
    return '左' if x < .38 else '右' if x > .62 else '中'


def person_boxes(boxes, width, height):
    for x1, y1, x2, y2, conf, cls in boxes:
        if cls != 0 or conf < .5 or x2 <= x1 or y2 <= y1:
            continue
        cx, bottom = (x1+x2)/(2*width), y2/height
        # 排除第三人称视角下最常见的自身大框以及右下角小地图。
        if bottom > .92 and .22 <= cx <= .66 and (y2-y1) > .27 * height:
            continue
        if cx > .8 and y1 > height * .64:
            continue
        yield (x1, y1, x2, y2, conf)


def person_sectors(boxes, width, height):
    return {sector((x1+x2)/(2*width)) for x1, _, x2, _, _ in person_boxes(boxes, width, height)}


def describe(now, cue, visual, scene=None):
    if cue and not 0 <= now-cue.at <= 1.35:
        cue = None
    people = visual[1] if visual and 0 <= now-visual[0] <= 1.4 else set()
    same = cue and cue.side in people and abs(visual[0]-cue.at) <= .8
    if same:
        text = f'{cue.side}侧人物与{cue.name}同侧'
        if scene and 0 <= now-scene.at <= 1 and scene.side == cue.side:
            text += f' · 同侧有{scene.name}'
        return text
    parts = []
    if people:
        parts.append('人物：' + '、'.join(s for s in SIDES if s in people))
    if cue:
        parts.append(f'{cue.name}：{cue.side}')
    return '  ·  '.join(parts) or '观察中 · 暂无明确线索'


class SoundDetector:
    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter
        self.model = Interpreter(model_path=str(MODELS / 'yamnet.tflite'), num_threads=1)
        self.model.allocate_tensors()
        self.input = self.model.get_input_details()[0]['index']
        self.output = self.model.get_output_details()[0]['index']

    def __call__(self, pcm, now):
        if np.max(np.abs(pcm)) < 1e-4:
            return None
        self.model.set_tensor(self.input, pcm.mean(axis=1, dtype=np.float32))
        self.model.invoke()
        return classify_stereo(pcm, self.model.get_tensor(self.output)[0], now)


def game_audio(pid):
    import capture_system_or_process_audio as audio
    # 进程树隔离失败即停用，不回退到系统混音或麦克风。
    return audio.capture(audio.process(pid, scope='tree'), silence_on_idle=True,
                         output_converter=audio.OutputConverter(rate=16000, channels=2, sample_format='f32'))


def load_person_model():
    from ultralytics import YOLO
    path = MODELS / 'yolo11n.pt'
    if not path.is_file():
        raise FileNotFoundError(path)
    model = YOLO(str(path), task='detect')
    if model.names.get(0) != 'person':
        raise ValueError('人物模型类别不匹配')
    return model


def person_rows(model, frame, cuda, *, close=False):
    # 贴脸时用小输入保留头肩整体轮廓；远处小目标仍用高分辨率。
    size = 640 if close else (1536 if cuda else 960)
    pred = model.predict(frame, classes=[0], conf=.5, verbose=False, imgsz=size,
                         device=0 if cuda else 'cpu', half=cuda)[0]
    return pred.boxes.data.tolist()


class Observer:
    """每次地面任务一个实例。音频独立读取，视觉只取最新帧，过期结果丢弃。"""
    def __init__(self, hwnd, cuda):
        import psutil
        import win32gui
        import win32process
        self.hwnd = hwnd
        self.pid = win32process.GetWindowThreadProcessId(hwnd)[1]
        if psutil.Process(self.pid).name().lower() != 'tslgame.exe':
            raise ValueError('当前窗口不属于 PUBG，已拒绝音频采集')
        self.foreground = win32gui.GetForegroundWindow
        self.cuda = cuda
        self.training = False
        self.training_detector = None  # 可在 start 前注入已加载的 OnnxHeadBodyDetector。
        self._training_unavailable = False
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.lock = threading.Lock()
        self.frame = self.cue = self.visual = self.scene = None
        self.last_frame = -float('inf')
        self.error = ''
        self.workers = []
        self.model = None
        self.previous = set()
        self.previous_time = -float('inf')

    def start(self, *, audio=True, background_vision=True):
        for enabled, name, run in ((audio, '音频', self._audio), (background_vision, '人物', self._vision)):
            if not enabled:
                continue
            worker = threading.Thread(target=self._guard, args=(name, run), daemon=True, name='observe-'+name)
            self.workers.append(worker)
            worker.start()

    def _guard(self, name, run):
        try:
            run()
        except Exception as exc:
            if not self.stop.is_set():
                self.error = f'{name}提示不可用：{type(exc).__name__}'
                print(f'{self.error}，{exc}')

    def cancel(self):
        self.stop.set()
        self.ready.set()

    def close(self):
        self.cancel()
        for worker in self.workers:
            worker.join(timeout=.4)
        with self.lock:
            self.frame = self.cue = self.visual = self.scene = None

    def submit(self, frame):
        now = time.monotonic()
        if self.stop.is_set() or now-self.last_frame < .24:
            return
        with self.lock:
            self.last_frame = now
            self.frame = (now, frame.copy())
            self.ready.set()

    def note_scene(self, detections, width):
        if not detections:
            return
        x1, _, x2, _, _, cls = max(detections, key=lambda row: row[4])
        if cls in (0, 1):
            self.scene = Cue(time.monotonic(), '门' if cls == 1 else '建筑', sector((x1+x2)/(2*width)))

    def status(self):
        if self.stop.is_set() or self.foreground() != self.hwnd:
            return '观察已停止'
        text = describe(time.monotonic(), self.cue, self.visual, self.scene)
        return self.error + ' · ' + text if self.error else text

    def _audio(self):
        detector = SoundDetector()
        if self.stop.is_set() or self.foreground() != self.hwnd:
            return
        buf = np.empty((0, 2), dtype=np.float32)
        with game_audio(self.pid) as stream:
            while not self.stop.is_set():
                if self.foreground() != self.hwnd:
                    self.cancel()
                    return
                outcome = stream.read(frames=1600, timeout_ms=150)
                if outcome.failure is not None:
                    raise RuntimeError(str(outcome.failure))
                if not outcome.frames:
                    self.stop.wait(.01)
                    continue
                if outcome.boundary_kind is not None:
                    buf = buf[:0]
                for block in outcome.blocks:
                    samples = np.frombuffer(block.to_bytes(), dtype='<f4').reshape(-1, 2)
                    buf = np.concatenate((buf, samples))
                if len(buf) >= SAMPLES:
                    now = time.monotonic()
                    cue = detector(buf[-SAMPLES:], now)
                    if cue:
                        self.cue = cue
                    buf = buf[-(SAMPLES-4000):]

    def _load_model(self):
        self.model = load_person_model()

    def _training_rows(self, frame, w, h, at):
        """只将 body 映射为人物；空列表是正常结果，None 才表示需要降级。"""
        try:
            from core.damage_mode import CLASS_BODY, CONF_THRESHOLD, OnnxHeadBodyDetector
            if self.training_detector is None:
                self.training_detector = OnnxHeadBodyDetector(MODELS / 'v26.onnx')
            def bodies(image):
                height, width = image.shape[:2]
                detections = self.training_detector.detect(image, frame_w=width, frame_h=height)
                return [(d.x1, d.y1, d.x2, d.y2, d.conf, 0) for d in detections
                        if d.cls == CLASS_BODY and CONF_THRESHOLD <= d.conf <= 1]

            rows = bodies(frame)
            # 320 输入容易漏掉远处小人，或把相邻道具当成躯干。仅在没有明确大目标、
            # 且还剩半帧预算时，用同一帧中央 60% 的细节覆盖该区域，不累加两次确认。
            if (min(w, h) >= 640 and not self.stop.is_set()
                    and not any(b-y >= .08*h and conf >= .68 for _, y, _, b, conf in person_boxes(rows, w, h))
                    and time.monotonic() - at <= TRAINING_MAX_AGE / 2):
                x, y = w // 5, h // 5
                detail = bodies(frame[y:h-y, x:w-x])
                rows = [box for box in rows if not (x < box[0] and box[2] < w-x and y < box[1] and box[3] < h-y)]
                rows.extend((l+x, t+y, r+x, b+y, conf, cls) for l, t, r, b, conf, cls in detail
                            if 0 < l < r < w-2*x and 0 < t < b < h-2*y)
            return rows
        except Exception as exc:
            # ONNX Runtime 的加载异常依赖具体后端；本次观察不逐帧重试。
            self._training_unavailable = True
            print(f'训练场人物模型不可用（{type(exc).__name__}），改用原人物模型。')
            return None

    def _yolo_rows(self, frame, *, close=False):
        if self.model is None:
            self._load_model()
        return person_rows(self.model, frame, self.cuda, close=close)

    def detect(self, frame, at, *, close=False):
        # 单排模式由地面线程同步推理，避免用上一次转视角之前的异步框。
        training = self.training
        if training and not _training_frame_fresh(at):
            return []
        h, w = frame.shape[:2]
        rows = None
        if training and not self._training_unavailable:
            rows = self._training_rows(frame, w, h, at)
            if rows is None and not _training_frame_fresh(at):
                return []  # 加载失败已超时，不再为旧帧启动第二个模型。
        if rows is None:
            rows = self._yolo_rows(frame, close=close and not training)
        if training and not _training_frame_fresh(at):
            return []  # 过期框不参与连续两帧确认。
        current = person_sectors(rows, w, h)
        stable = current & self.previous if at-self.previous_time < 1.6 else set()
        self.visual = (at, stable)
        self.previous, self.previous_time = current, at
        if close and not training:
            # 近战另按视角排除自身；声画提示和枪械流程仍使用原过滤器。
            return [(x, y, r, b, conf) for x, y, r, b, conf, cls in rows if cls == 0]
        return list(person_boxes(rows, w, h))

    def _vision(self):
        while not self.stop.is_set():
            if not self.ready.wait(.2):
                continue
            with self.lock:
                item, self.frame = self.frame, None
                self.ready.clear()
            if not item or self.stop.is_set() or self.foreground() != self.hwnd:
                continue
            at, frame = item
            if time.monotonic()-at > 1:
                continue
            self.detect(frame, at)

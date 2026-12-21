import time
from threading import RLock
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import os
import ctypes  # 🚀 新增：用于调用 Windows 底层硬件 API

# ===================================================================
# 🛡️ 硬件防烧毁：定义 Windows 电源状态结构体
# ===================================================================
class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ('ACLineStatus', ctypes.c_byte),
        ('BatteryFlag', ctypes.c_byte),
        ('BatteryLifePercent', ctypes.c_byte),
        ('SystemStatusFlag', ctypes.c_byte),
        ('BatteryLifeTime', ctypes.c_ulong),
        ('BatteryFullLifeTime', ctypes.c_ulong),
    ]

# ===================================================================
# 🛡️ 方案三：彻底掐断 YOLO 底层所有的联网自检...
# ===================================================================
# 🛡️ 方案三：彻底掐断 YOLO 底层所有的联网自检、更新与上报！(极速启动)
# 注意：必须写在 import ultralytics 之前！
# ===================================================================
os.environ['YOLO_VERBOSE'] = 'False'        # 关闭啰嗦的详细日志
os.environ['YOLO_UPDATE_CHECK'] = 'False'   # 严禁它去连外网检查新版本
os.environ['WANDB_DISABLED'] = 'true'       # 禁用第三方统计工具探测
os.environ['YOLO_TRACK'] = 'False'          # 彻底禁用遥测
import cv2
import math
import random
import glob
import threading
import pydirectinput
import win32api
import win32con
import win32gui
import torch
from ultralytics import YOLO

from config import Config
from core import humanize, keybinds
from core.aim import HumanAim
from core.ground import DoorEntry, DoorPrompt, LocalRoute
from core.damage import DamageGate, read_damage
from core.observer import Observer
from core.daily_supply import DailySupplyGate, DailySupplyRunner
from core.circle_runner import CircleRunner
from core.resource_walker import ResourceWalker
from core.damage_mode import DamageRunner
from core.prestart import PreStartSetup
from core.strategy import StrategySettings
from logic.solo import SoloPlay, cursor_visible
from core.mixins import WindowMixin, VisionMixin, MathMixin, ActionMixin


class PUBGSmartMarkerV9(WindowMixin, VisionMixin, MathMixin, ActionMixin):
    def __init__(self):
        # 初始化状态
        self._input_lock = RLock()
        self._ground_keys = None
        self.pubg_hwnd = None
        self.running = True
        self.is_paused = False
        # 动态绑定 Config 中的变量
        self.image_dir = Config.IMAGE_DIR
        self.model_path = Config.MODEL_PATH
        self.ref_width = Config.REF_WIDTH
        self.ref_height = Config.REF_HEIGHT
        self.MAP_SIZE = Config.MAP_SIZE
        self.jump_distance_threshold = Config.JUMP_DISTANCE_THRESHOLD
        self.target_points = Config.TARGET_POINTS.copy()
        self.thresholds = Config.THRESHOLDS.copy()
        self.secondary_password = getattr(Config, 'SECONDARY_PASSWORD', "131932")
        # 键位绑定（逻辑动作 → 实际键名），来自 keybinds.json，可在控制台修改
        self.keybinds = keybinds.load()
        self.damage_gate = DamageGate(Config.ROOT_DIR / 'damage_history.json')
        self._tracking_damage = False
        self._match_requested = False
        self.stop_after_match = False
        self.landing_click = False
        self.landing_interval = 1.0
        self._landing_pending = False
        self._landing_map_open = False
        self._landing_map_down = False
        self.observe_enabled = False
        self.solo_enabled = False
        self.observer = None
        self.observe_error = ''
        # 细节设置（模式/补给/补点/组队/进圈等）由控制台在启动前写入
        self.strategy = StrategySettings()
        self._daily_gate = DailySupplyGate()
        self._daily_runner = DailySupplyRunner(self)
        self._prestart = PreStartSetup(self)
        self._circle_runner = CircleRunner(self)
        self._resource_walker = ResourceWalker(self)
        self._damage_runner = DamageRunner(self)
        self._daily_done_this_match = False
        self._prestart_done = False

        # 🌟 方案一：懒加载，先把模型置为空，此时不读硬盘！
        self.yolo_model = None
        self._endgame_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ui-scan')
        self._endgame_scan = None
        self._next_endgame = 0.0
        self._next_full_f = 0.0
        self.toilet_class_id = 0
        self.door_class_id = 1

        print("📦 正在极速加载 UI 资源库...")

        self.start_btn_template = self._load_img("start_btn.png")
        self.loading_template = self._load_img("loading.png")
        self.count4_template = self._load_img("count4.png")
        self.user_template = self._load_img("user.png")
        self.feiji_template = self._load_img("feiji.png")
        self.target_template = self._load_img("target.png")
        self.naozhong_template = self._load_img("naozhong.png")
        self.leave_game_template = self._load_img("leave_game.png")
        self.password_template = self._load_img("password.png")
        self.err_template = self._load_img("err.png")
        self.back_template = self._load_img("back.png")
        self.next_template = self._load_img("next.png")
        self.confirm_template = self._load_img("confirm.png")
        self.close_template = self._load_img("close.png")
        self.cancel_template = self._load_img("cancle.png")
        self.flying_ui_template = self._load_img("flying_ui.png")

        # ====================================================
        # 🌟 雷达参数与多重目标库加载
        # ====================================================
        self.mm_offset_x = -25
        self.mm_offset_y = -10
        self.mm_size_adjust = 0
        self.radar_templates = []
        search_pattern = os.path.join(self.image_dir, "target*.png")
        for t_path in glob.glob(search_pattern):
            name = os.path.basename(t_path)
            template, mask = self._load_template_with_mask(t_path)
            if template is not None:
                self.radar_templates.append({"name": name, "template": template, "mask": mask})

        self.is_waiting_for_jump = False
        self.best_jump_point_coords = None
        self.has_marked_this_match = False
        self.initial_target_coords = None

        # 用 GetAsyncKeyState 轮询热键，不装全局键盘钩子（低层钩子本身容易被安全软件盯上）
        self._hotkey_stop = threading.Event()
        self._last_home_down = False
        self._hotkey_thread = threading.Thread(target=self._poll_hotkeys, daemon=True,
                                               name='hotkey-poll')
        self._hotkey_thread.start()
        print("💡 快捷键已启动：【F8】靶场启停，【HOME】暂停/继续，【END】紧急停止")
        print("=" * 60)

    def _poll_hotkeys(self):
        """轻量轮询 HOME 键，检测按下沿；不注册任何系统钩子。"""
        while not getattr(self, '_hotkey_stop', None) or not self._hotkey_stop.is_set():
            try:
                down = self._key_down(win32con.VK_HOME)
                if down and not self._last_home_down:
                    self.toggle_pause()
                self._last_home_down = down
            except Exception:
                pass
            time.sleep(0.04)

    def init_yolo(self):
        """🌟 专属的点火函数：只有在用户输入了 1 或 2 之后，才执行这一步"""
        if self.yolo_model is None:
            print("\n" + "=" * 60)
            print("🧠 正在唤醒 YOLOv8 视觉中枢 (引擎加速模式)...")
            self.yolo_model = YOLO(self.model_path, task='detect')
            self._use_cuda = torch.cuda.is_available()
            # 首次初始化/编译放在进入游戏前，按实际输入宽高比预热。
            list(self._detections(np.zeros((1080, 1920, 3), dtype=np.uint8)))
            print(f"推理设备: {'CUDA FP16' if self._use_cuda else 'CPU FP32'} | imgsz={Config.YOLO_IMGSZ}")
            print("✅ 大脑加载完毕，已具备实战视力！")
            print("=" * 60)

    def _detections(self, frame):
        results = self.yolo_model.predict(source=frame, conf=0.5, classes=[0, 1],
                                          device=0 if self._use_cuda else 'cpu',
                                          half=self._use_cuda, imgsz=Config.YOLO_IMGSZ, verbose=False)
        for result in results:
            # 单次转回 CPU，避免每个框的坐标、类别和置信度分别同步 GPU。
            yield from result.boxes.data.tolist()

    def _load_template_with_mask(self, path):
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None, None
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), None
        if img.shape[2] == 4:
            alpha = img[:, :, 3]
            # 全不透明的 PNG 无需走昂贵的带掩码匹配路径。
            mask = None if np.all(alpha == 255) else alpha.copy()
            return img[:, :, :3].copy(), mask
        return img, None

    def _interaction_score(self, frame, template, *, verify=False):
        if template is None:
            return 0.0
        now = time.monotonic()
        if verify or now >= self._next_full_f:
            self._next_full_f = now + Config.INTERACT_FULL_SCAN
            roi = frame
        else:
            h, w = frame.shape[:2]
            roi = frame[h * 3 // 10:h * 3 // 4, w * 3 // 10:w * 3 // 4]
            if roi.shape[0] < template.shape[0] or roi.shape[1] < template.shape[1]:
                roi = frame
        return cv2.minMaxLoc(cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED))[1]

    def get_radar_distance(self, game_img):
        if game_img is None: return None
        h_real, w_real = game_img.shape[:2]
        base_size = int(h_real * 0.42)
        mm_size = base_size + self.mm_size_adjust
        base_offset_y = int(h_real * 0.02)
        base_offset_x = 0

        mm_x1 = w_real - mm_size + base_offset_x + self.mm_offset_x
        mm_y1 = h_real - mm_size - base_offset_y + self.mm_offset_y
        mm_x1 = max(0, min(mm_x1, w_real - 10))
        mm_y1 = max(0, min(mm_y1, h_real - 10))
        mm_x2 = min(mm_x1 + mm_size, w_real)
        mm_y2 = min(mm_y1 + mm_size, h_real)

        minimap = game_img[mm_y1:mm_y2, mm_x1:mm_x2]
        actual_h, actual_w = minimap.shape[:2]

        best_val = -1
        best_loc = None
        best_shape = None

        for t_data in self.radar_templates:
            if t_data["mask"] is not None:
                res = cv2.matchTemplate(minimap, t_data["template"], cv2.TM_CCOEFF_NORMED, mask=t_data["mask"])
            else:
                res = cv2.matchTemplate(minimap, t_data["template"], cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > best_val:
                best_val = max_val
                best_loc = max_loc
                best_shape = t_data["template"].shape[:2]

        user_x, user_y = actual_w // 2, actual_h // 2
        if best_val > 0.45:
            th, tw = best_shape
            target_x = best_loc[0] + tw // 2
            target_y = best_loc[1] + th // 2
            dist = math.hypot(target_x - user_x, target_y - user_y)
            return dist
        return None

    def _release_ground_keys(self):
        # 只释放当前任务实际按下的键。单键释放失败时继续处理其余键，保留失败项供重试。
        with self._input_lock:
            if self._ground_keys is None:
                return
            for key, held in self._ground_keys.items():
                if not held:
                    continue
                try:
                    if pydirectinput.keyUp(self.bind_key(key), _pause=False) is False:
                        raise RuntimeError('系统未确认松键')
                    self._ground_keys[key] = False
                except Exception as exc:
                    print(f'松开 {key} 失败：{exc}')

    def _ensure_keys_released(self):
        """在输入锁内调用。失败时保留旧映射和未松开的键，供停止流程重试。"""
        self._release_ground_keys()
        if self._ground_keys and any(self._ground_keys.values()):
            self.running = False
            raise RuntimeError('仍有移动键未释放，已停止任务，请检查键盘后重试')

    def apply_keybinds(self, bindings, *, persist=False):
        """先按旧映射松键，保存成功后再切换内存中的键位。"""
        clean = keybinds.validate(bindings, allow_missing=False)
        with self._input_lock:
            self._ensure_keys_released()
            if persist:
                keybinds.save(clean)
            self.keybinds = dict(clean)
        return dict(clean)

    def _cancel_observer(self):
        observer = getattr(self, 'observer', None)
        if observer is not None:
            observer.cancel()

    def _close_observer(self):
        observer = getattr(self, 'observer', None)
        self.observer = None
        if observer is not None:
            observer.close()

    def _observe_frame(self, frame):
        solo = getattr(self, 'solo_enabled', False)
        if not (solo or getattr(self, 'observe_enabled', False)) or self.observe_error:
            return
        if self.observer is not None and self.observer.stop.is_set():
            self._close_observer()
        try:
            with self._input_lock:
                if not self.running or self.is_paused or win32gui.GetForegroundWindow() != self.pubg_hwnd:
                    return
                if self.observer is None:
                    self.observer = Observer(self.pubg_hwnd, self._use_cuda)
                    if solo:
                        self.observer.start(audio=self.observe_enabled, background_vision=False)
                    else:
                        self.observer.start()
                observer = self.observer
            if not solo:
                observer.submit(frame)
        except Exception as exc:
            self.observe_error = '声画提示不可用'
            print(f'{self.observe_error}：{exc}')
            self._close_observer()
            if solo:
                raise RuntimeError('无法验证单排游戏窗口，已停止任务。') from exc

    def request_stop(self):
        with self._input_lock:
            self.running = False
            self.is_paused = False
            self._cancel_observer()
            self._release_ground_keys()

    def toggle_pause(self):
        with self._input_lock:
            if not self.running:
                return
            self.is_paused = not self.is_paused
            if self.is_paused:
                self._cancel_observer()
                self._release_ground_keys()
                if self._ground_keys and any(self._ground_keys.values()):
                    self.request_stop()
                    print('暂停时松键失败，已停止任务，请检查键盘状态。')
                    return
            print('⏸️ 脚本已暂停' if self.is_paused else '▶️ 脚本继续运行')

    def _ground_input_allowed(self):
        with self._input_lock:
            if not self.running or self.is_paused:
                return False
            if not self.pubg_hwnd or win32gui.GetForegroundWindow() != self.pubg_hwnd:
                self.request_stop()
                print('游戏窗口失去焦点，已停止当前任务。请切回游戏后重新启动。')
                return False
            return True

    def _set_ground_key(self, key, state):
        with self._input_lock:
            if self._ground_keys is None or self._ground_keys[key] == state:
                return
            if state and not self._ground_input_allowed():
                return
            action = pydirectinput.keyDown if state else pydirectinput.keyUp
            # key 是逻辑名（'w' / 'shift' ... 也兼容直接写实际键名），发送时按当前键位表解析
            if action(self.bind_key(key)) is False:
                self.request_stop()
                raise RuntimeError(f'按键状态变更失败：{key}')
            self._ground_keys[key] = state

    def _ground_press(self, key):
        if self._ground_input_allowed():
            self.human_key_tap(key)

    def _ground_press_twice(self, key):
        """连按两次：两次之间的间隔随机，避免等距敲击。"""
        for i in range(2):
            if not self._ground_input_allowed():
                return
            self.human_key_tap(key)
            if i == 0:
                time.sleep(humanize.lognormal_delay(0.13, 0.35, 0.07, 0.26))

    def _ground_interact(self):
        """交互键（默认 F）：走与其它按键一致的 SendInput 路径和随机按住时长。"""
        if not self._ground_input_allowed():
            return False
        self.human_key_tap('f')
        return True

    def _human_react(self, lo=0.14, med=0.22, hi=0.36):
        """看到可交互提示后的反应延迟。"""
        time.sleep(humanize.react_time(lo, med, hi))

    def _human_click(self, x, y, **kwargs):
        """真人化点击：高斯落点抖动 + 曲线移动 + 随机按住时长。"""
        if not self._wait_while_running(0):
            return False
        x, y = humanize.jitter_point(x, y)
        self.human_click(x, y, **kwargs)

    def _human_key(self, key):
        """地图/交互类单键按一下（带随机按住时长）。"""
        if not self._wait_while_running(0):
            return False
        return self.human_key_tap(key)

    def _human_key_hold(self, key, duration=None):
        if not self._wait_while_running(0):
            return False
        return self.human_key_hold(key, duration)

    def _aim_controller(self, name, **params):
        """按名字缓存 HumanAim 控制器，供各状态机共享。"""
        aims = getattr(self, '_aims', None)
        if aims is None:
            aims = self._aims = {}
        ctrl = aims.get(name)
        if ctrl is None:
            ctrl = aims[name] = HumanAim(**params)
        return ctrl

    @staticmethod
    def _key_down(vk):
        return bool(win32api.GetAsyncKeyState(vk) & 0x8000)

    def check_power_safe(self):
            curr_time = time.time()
            # 控制频率：每 5 秒读取一次底层硬件状态，防卡顿
            if curr_time - getattr(self, 'last_power_check_time', 0) > 5.0:
                self.last_power_check_time = curr_time
                try:
                    status = SYSTEM_POWER_STATUS()
                    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))

                    # ACLineStatus: 0 = 电池供电(断电), 1 = 交流电供电, 255 = 未知状态
                    if status.ACLineStatus == 0:
                        print("\n\n" + "💥" * 25)
                        print("🚨🚨🚨 [硬件防烧毁最高警报] 🚨🚨🚨")
                        print("⚠️ 警告：检测到宿舍已断电，当前正在使用【电池】供电！")
                        print("⚠️ 高负载下电池放电极易击穿显卡供电模块！")
                        print("⚠️ 引擎立即执行紧急物理切断！！！")
                        print("💥" * 25 + "\n\n")
                        self.running = False  # 强行拉下程序的总闸
                        return False
                except Exception:
                    pass
            return self.running
    def check_interrupt(self):
        # 暂停由各阶段处理，此处只判断是否要终止。
        if not self.check_power_safe():
            return True  # 发现断电，立刻向全系统广播中断信号！
        if self._key_down(win32con.VK_END):
            self.running = False
            return True
        return not self.running

    def handle_secondary_password(self, game_img, window_info):
        found_pwd, conf_pwd, pos_pwd = self.find_image(game_img, 'password')
        if found_pwd:
            print(f"\n   🔐 拦截到【二级密码】验证弹窗 (匹配度:{conf_pwd:.2f})！挂起其他操作...")
            win_x, win_y = window_info['screen_pos']
            bor_x, bor_y = window_info['border']
            real_w, real_h = window_info['real_client_size']
            real_click_x = int(pos_pwd[0] * (real_w / 1920.0))
            real_click_y = int(pos_pwd[1] * (real_h / 1080.0))
            self._human_react()
            self._human_click(win_x + bor_x + real_click_x, win_y + bor_y + real_click_y)
            time.sleep(humanize.lognormal_delay(0.5, 0.25, 0.3, 0.85))
            password = self.secondary_password
            for i, char in enumerate(password):
                pydirectinput.keyDown(char, _pause=False)
                try:
                    time.sleep(humanize.hold_time(0.045, 0.075, 0.14))
                finally:
                    pydirectinput.keyUp(char, _pause=False)
                if i < len(password) - 1:
                    pause = 0.28 if random.random() < 0.08 else 0.0
                    time.sleep(humanize.lognormal_delay(0.22, 0.32, 0.12, 0.42) + pause)
            time.sleep(humanize.lognormal_delay(0.5, 0.25, 0.3, 0.85))
            latest_img, _ = self.capture_game_screen()
            if latest_img is not None:
                found_conf, conf_val, pos_conf = self.find_image(latest_img, 'confirm')
                if found_conf:
                    real_conf_x = int(pos_conf[0] * (real_w / 1920.0))
                    real_conf_y = int(pos_conf[1] * (real_h / 1080.0))
                    self._human_react()
                    self._human_click(win_x + bor_x + real_conf_x, win_y + bor_y + real_conf_y)
                    time.sleep(humanize.lognormal_delay(0.3, 0.3, 0.18, 0.55))
                    self._human_click(win_x + bor_x + real_conf_x, win_y + bor_y + real_conf_y)
                else:
                    self._human_key('enter')
            time.sleep(humanize.lognormal_delay(3.0, 0.12, 2.4, 3.8))
            return True
        return False

    _ENDGAME_BUTTONS = ('err', 'confirm', 'close', 'next', 'back', 'cancel')

    _RESULT_BUTTONS = ('back', 'next', 'close', 'confirm')

    def _result_visible(self, frame, button=None):
        if frame is None:
            return False
        bottom = frame[int(frame.shape[0] * .4):]
        names = (button,) if button else self._RESULT_BUTTONS
        return any(self.find_image(bottom, name)[0] for name in names)

    def _check_damage(self, frame, button=None):
        """只信任同一结算页连续两帧一致的值，且不能在失焦后继续点击。"""
        if not self._ground_input_allowed():
            return None
        first = read_damage(frame)
        if first is None or not self._ground_input_allowed():
            return None
        other, _ = self.capture_game_screen()
        if not self._result_visible(other, button):
            return None
        second = read_damage(other)
        return first if second == first and self._ground_input_allowed() else None

    def review_damage(self):
        """只读复核：用户自行切回游戏，不启动游戏或代替用户点按钮。"""
        print('请在 4 秒内切回 PUBG，保持个人伤害结算页可见。')
        if not self._wait_while_running(4):
            return
        self.pubg_hwnd = win32gui.FindWindow(None, "PUBG：绝地求生 ")
        if not self.pubg_hwnd or win32gui.GetForegroundWindow() != self.pubg_hwnd:
            print('未在前台找到游戏，请重试。')
            return
        frame, _ = self.capture_game_screen()
        if not self._result_visible(frame):
            print('未检测到结算页，请保留“返回至大厅”或“继续”等按钮后重试。')
            return
        value = self._check_damage(frame)
        if value is None:
            print('未能确认个人伤害，请保持结算页清晰、静止后重试。')
        elif self.damage_gate.review(value):
            print(f'已确认伤害 {value}，限制解除。请手动启动下一组。')
        else:
            print(f'复核伤害：{value}。未修改本组记录。')

    def _scan_endgame(self, bottom_half):
        # 工作线程只读画面、返回候选名称，绝不发送输入。
        for name in self._ENDGAME_BUTTONS:
            if self.find_image(bottom_half, name)[0]:
                return name
        return None

    def handle_endgame(self, game_img, window_info, *, moving=False):
        if game_img is None: return False
        h, w = game_img.shape[:2]
        bottom_half = game_img[int(h * 0.4):h, 0:w]
        buttons = self._ENDGAME_BUTTONS
        if moving:
            now = time.monotonic()
            candidate = None
            if self._endgame_scan is not None:
                if not self._endgame_scan.done():
                    return False
                candidate = self._endgame_scan.result()
                self._endgame_scan = None
            if now >= self._next_endgame and not candidate:
                self._next_endgame = now + Config.ENDGAME_INTERVAL
                self._endgame_scan = self._endgame_pool.submit(self._scan_endgame, bottom_half.copy())
            if not candidate or self.is_paused or not self.running:
                return False
            # 旧帧的候选必须在当前画面重新命中，不能使用旧坐标点击。
            buttons = (candidate,)
        for btn_name in buttons:
            found, conf, pos = self.find_image(bottom_half, btn_name)
            if found:
                if moving and (self.is_paused or self.check_interrupt() or
                               win32gui.GetForegroundWindow() != self.pubg_hwnd):
                    return False
                self._cancel_observer()
                tracking = getattr(self, '_tracking_damage', False)
                if tracking and btn_name in self._RESULT_BUTTONS:
                    if self._match_requested and btn_name in ('back', 'next'):
                        self.damage_gate.begin()
                    if self.damage_gate.state.active:
                        self._release_ground_keys()
                        value = self._check_damage(game_img, btn_name)
                        self.damage_gate.observe(value)
                        if value is not None:
                            print(f'结算页个人伤害：{value}')
                        if not self._ground_input_allowed():
                            return True
                        # OCR 期间可能换页，不能继续点击旧按钮。
                        fresh, _ = self.capture_game_screen()
                        if not self._result_visible(fresh, btn_name):
                            return True
                print(f"\n   💀 发现脱战按钮 [{btn_name}.png]！执行脱战！")
                win_x, win_y = window_info['screen_pos']
                bor_x, bor_y = window_info['border']
                real_w, real_h = window_info['real_client_size']
                if btn_name == 'back':
                    real_click_x = int((1920 * 0.08) * (real_w / 1920.0))
                else:
                    real_click_x = int(pos[0] * (real_w / 1920.0))
                real_click_y = int((pos[1] + int(h * 0.4)) * (real_h / 1080.0))
                self._human_react()
                self._human_click(win_x + bor_x + real_click_x, win_y + bor_y + real_click_y)
                # 结算可能有多页，逐页识别；不要让第二次点击跳过伤害页。
                if not tracking or btn_name not in self._RESULT_BUTTONS:
                    time.sleep(humanize.lognormal_delay(0.5, 0.25, 0.3, 0.85))
                    self._human_click(win_x + bor_x + real_click_x, win_y + bor_y + real_click_y)
                time.sleep(humanize.lognormal_delay(1.5, 0.2, 1.1, 2.0))
                return True
        return False

    def reset_tactical_target(self, window_info):
        if not self.initial_target_coords: return False
        self.stop_all_movement()
        self._human_key('m')
        time.sleep(humanize.lognormal_delay(1.5, 0.2, 1.1, 2.0))
        self._human_key('delete')
        time.sleep(humanize.lognormal_delay(0.5, 0.25, 0.3, 0.8))
        game_img, new_window_info = self.capture_game_screen()
        if game_img is None: self._human_key('m'); return False
        screen_x, screen_y = self.convert_to_screen(self.initial_target_coords, new_window_info)
        if screen_x is not None and screen_y is not None:
            self._human_click(screen_x, screen_y, button='right')
        self._human_key('m')
        time.sleep(humanize.lognormal_delay(1.0, 0.2, 0.7, 1.4))
        self.compass_align(window_info)
        return True

    def smart_mark(self, flight_path, window_info):
        print("\n" + "=" * 60)
        print("🗺️  计算航线与精确标点...")
        print("=" * 60)
        best_target, best_coords, min_dist = self.find_best_target(flight_path)
        screen_x, screen_y = self.convert_to_screen(best_coords, window_info)
        if screen_x is not None and screen_y is not None:
            time.sleep(humanize.react_time(0.1, 0.16, 0.26))
            self._human_click(screen_x, screen_y, button='right')
            print(f"   🎯 已直接标记精确坐标点: {best_target['name']}")
            self.initial_target_coords = best_coords
            self.current_target_id = best_target['id']
            if min_dist > 100.0:
                print(f"\n⛔ 警告: 目标点 {best_target['name']} 理论最短距离为 {min_dist:.1f}px")
                print("⛔ 距离超过战术底线 (100px)！航线过偏，准备主动秒退本局...")
                self._human_key_hold('m', humanize.hold_time(0.08, 0.12, 0.2))
                time.sleep(humanize.lognormal_delay(1.0, 0.2, 0.75, 1.35))
                self._human_key('esc')
                time.sleep(humanize.lognormal_delay(1.0, 0.2, 0.75, 1.35))
                clicked_leave = False
                game_img, new_window_info = self.capture_game_screen()
                if game_img is not None:
                    found, conf, pos = self.find_image(game_img, 'leave_game')
                    if found:
                        win_x, win_y = new_window_info['screen_pos']
                        bor_x, bor_y = new_window_info['border']
                        real_w, real_h = new_window_info['real_client_size']
                        rx = int(pos[0] * (real_w / 1920.0));
                        ry = int(pos[1] * (real_h / 1080.0))
                        self._human_react()
                        self._human_click(win_x + bor_x + rx, win_y + bor_y + ry)
                        clicked_leave = True
                if not clicked_leave:
                    virtual_cx = 150;
                    virtual_cy = 500
                    click_x, click_y = self.virtual_to_real_screen(virtual_cx, virtual_cy, window_info)
                    if click_x and click_y:
                        self._human_click(click_x, click_y)
                time.sleep(humanize.lognormal_delay(1.0, 0.2, 0.75, 1.35))
                self.is_waiting_for_jump = False
                self.has_marked_this_match = False
                return False

            print("\n🔄 保持地图打开，等待跳伞...\n")
            self.is_waiting_for_jump = True
            self.best_jump_point_coords = best_coords
            try:
                return self.wait_for_jump(window_info, min_dist) is True
            finally:
                self.is_waiting_for_jump = False
        return False

    def wait_for_jump(self, window_info, theoretical_min_dist):
        print("🪂 启动实时空降追踪模式 (纯动能追踪版)...")
        jump_loop_count = 0
        min_recorded_dist = float('inf')
        base_trigger = theoretical_min_dist + 50.0
        real_time_trigger = min(max(base_trigger, 80.0), 150.0)

        time.sleep(humanize.lognormal_delay(2.0, 0.15, 1.6, 2.5))
        last_endgame_check = time.time()
        jump_timeout_start = None
        has_boarded_plane = False
        last_seen_time = time.time()
        last_user_pos = None
        last_user_pos_time = time.time()
        fly_past_counter = 0

        def execute_safe_jump(current_win_info, j_dist):
            cw, ch = current_win_info['game_size']
            cx = current_win_info['screen_pos'][0] + current_win_info['border'][0] + int(cw / 2)
            cy = current_win_info['screen_pos'][1] + current_win_info['border'][1] + int(ch / 2)
            self._human_click(cx, cy)
            time.sleep(humanize.lognormal_delay(0.3, 0.25, 0.2, 0.5))

            self._human_key_hold('m', humanize.hold_time(0.1, 0.18, 0.3))
            time.sleep(humanize.lognormal_delay(0.5, 0.25, 0.32, 0.8))
            self._human_key_hold('f', humanize.hold_time(0.1, 0.16, 0.28))
            time.sleep(humanize.lognormal_delay(0.5, 0.25, 0.32, 0.8))
            self._human_key_hold('v', humanize.hold_time(0.06, 0.1, 0.18))

            self.is_waiting_for_jump = False
            time.sleep(humanize.lognormal_delay(0.5, 0.25, 0.32, 0.8))
            return self.execute_ai_bot_behavior(current_win_info, jump_distance=j_dist) is True

        while self.running and jump_loop_count < 600:
            if self.is_paused: time.sleep(1); continue
            jump_loop_count += 1
            game_img, new_window_info = self.capture_game_screen()
            if game_img is None: time.sleep(0.2); continue

            if time.time() - last_endgame_check > 2.0:
                if self.handle_endgame(game_img, new_window_info):
                    self.is_waiting_for_jump = False
                    return False
                last_endgame_check = time.time()

            found_nao, nao_conf, _ = self.find_image(game_img, 'naozhong')
            if not found_nao:
                self._human_key_hold('m', humanize.hold_time(0.07, 0.11, 0.2))
                time.sleep(humanize.lognormal_delay(1.0, 0.2, 0.75, 1.35))

            found_count4, _, _ = self.find_image(game_img, 'count4')
            if found_count4:
                jump_timeout_start = None
                has_boarded_plane = False
                last_user_pos = None
                time.sleep(humanize.lognormal_delay(0.5, 0.25, 0.32, 0.8))
                continue

            mx, my = new_window_info['map_offset']
            map_img = game_img[my:my + self.MAP_SIZE, mx:mx + self.MAP_SIZE]

            # ==================================================
            # 📊 第一步：先把所有嫌疑人的得分都算出来！
            # ==================================================
            # 1. 用 user 的照片去匹配
            user_found_raw, user_pos_raw, user_conf_raw, _ = self.find_user_on_map(map_img)
            # 已有本局精确标点时，无须再对整张地图搜索一次黄点。
            target_pos = self.best_jump_point_coords
            if target_pos is None:
                _, _, target_pos = self.find_image(map_img, 'target')
            found_feiji, conf_feiji, pos_feiji = self.find_image_in_map(map_img, 'feiji')

            # ==================================================
            # 🖨️ 视觉雷达监控 (每 1 秒强制换行打印一次，绝不被覆盖)
            # ==================================================
            curr_sec = int(time.time())
            last_print_sec = getattr(self, 'last_radar_print_sec', 0)

            if curr_sec > last_print_sec:
                print(
                    f"   📊 [视觉雷达] User得分:{user_conf_raw:.2f} | 标点:{target_pos} | 飞机得分:{conf_feiji:.2f}")
                self.last_radar_print_sec = curr_sec

            # ==================================================
            # 🚀 第三步：极简逻辑判定 (只认高分！)
            # ==================================================
            if found_feiji and conf_feiji > 0.50:  # 稍微放宽点飞机的条件，防止蓝海/绿地背景干扰
                user_found = True
                user_pos = pos_feiji
                user_conf = conf_feiji
            else:
                user_found = user_found_raw
                user_pos = user_pos_raw
                user_conf = user_conf_raw

                # 🛡️ 核心修改：大道至简！把原本 0.48 的门槛直接拔高到 0.65！
                # 这样即使它把 target 认成了 user (得分大概0.5左右)，也绝对及格不了！
                if user_found and user_conf < 0.89:
                    user_found = False

            if user_found:
                last_seen_time = time.time()
                if not has_boarded_plane:
                    if last_user_pos is not None:
                        move_dist = math.sqrt(
                            (user_pos[0] - last_user_pos[0]) ** 2 + (user_pos[1] - last_user_pos[1]) ** 2)
                        time_diff = time.time() - last_user_pos_time
                        if move_dist > 200.0:
                            has_boarded_plane = True
                            jump_timeout_start = time.time()
                            min_recorded_dist = float('inf')
                        elif time_diff > 1.5:
                            speed = move_dist / time_diff
                            if speed > 15.0:
                                has_boarded_plane = True
                                jump_timeout_start = time.time()
                                min_recorded_dist = float('inf')
                            else:
                                last_user_pos = user_pos
                                last_user_pos_time = time.time()
                    else:
                        last_user_pos = user_pos
                        last_user_pos_time = time.time()
                else:
                    if last_user_pos is not None:
                        move_dist = math.sqrt(
                            (user_pos[0] - last_user_pos[0]) ** 2 + (user_pos[1] - last_user_pos[1]) ** 2)
                        time_diff = time.time() - last_user_pos_time
                        if time_diff < 1.0 and move_dist > 80.0: user_found = False
                    if user_found:
                        last_user_pos = user_pos
                        last_user_pos_time = time.time()

            if has_boarded_plane and jump_timeout_start:
                time_since_last_seen = time.time() - last_seen_time
                total_flight_time = time.time() - jump_timeout_start
                if time_since_last_seen > 5.0 or total_flight_time > 90.0:
                    return execute_safe_jump(new_window_info, 150.0)

            if user_found and target_pos is not None:
                target_x, target_y = target_pos
                dist = math.sqrt((user_pos[0] - target_x) ** 2 + (user_pos[1] - target_y) ** 2)
                if dist > min_recorded_dist + 200:
                    pass
                elif dist < min_recorded_dist:
                    min_recorded_dist = dist

                if has_boarded_plane:
                    flight_time = time.time() - jump_timeout_start
                    if int(time.time() * 10) % 10 == 0:
                        print(
                            f"   ✈️ 航班监控 -> 当前距标点: {dist:.1f}px | 跳伞红线: {real_time_trigger:.1f}px | 已飞: {flight_time:.1f}秒",
                            end='\r')
                if dist <= real_time_trigger+20:
                    if has_boarded_plane:
                        flight_time = time.time() - jump_timeout_start
                        print("\n" + "=" * 50)
                        print("🚨 [跳伞引擎] 触发跳舱指令！")
                        print("   🔍 触发原因核查：")
                        print(f"      1. 实时距离 (dist) : {dist:.1f} px")
                        print(f"      2. 动态阈值 (trigger): {real_time_trigger+20:.1f} px")
                        print(f"      3. 判定公式        : {dist:.1f} <= {real_time_trigger+20:.1f} -> 成立！")
                        print(f"      4. 上飞机时长      : {flight_time:.1f} 秒")
                        print("=" * 50)
                        if time.time() - jump_timeout_start > 5.0:
                            return execute_safe_jump(new_window_info, dist)

                if has_boarded_plane and dist > min_recorded_dist + 50 and min_recorded_dist != float('inf'):
                    fly_past_counter += 1
                    if fly_past_counter >= 3:
                        if min_recorded_dist <= 150.0:
                            return execute_safe_jump(new_window_info, min_recorded_dist)
                        else:
                            self._human_key('m')
                            self.is_waiting_for_jump = False;
                            self.has_marked_this_match = True
                            return False
                else:
                    fly_past_counter = 0
            time.sleep(humanize.lognormal_delay(0.05, 0.3, 0.025, 0.085))

        self.is_waiting_for_jump = False
        if self.running:
            self._human_key_hold('m', humanize.hold_time(0.07, 0.11, 0.2))
        return False

    def execute_ai_bot_behavior(self, window_info, jump_distance=0.0):
        cw, ch = window_info['game_size']
        center_x = cw / 2
        print("\n" + "=" * 60)
        print("🤖 [AI大本营] 实战空降 -> 桥接视觉本能突击 (已优化防拉扯)")
        print("=" * 60)
        time.sleep(humanize.lognormal_delay(1.0, 0.3, 0.55, 1.8))
        # self.compass_align(window_info)
        # ==========================================================
        # 🧭 类人空降校准：先反应、再分几次限速修正，接近后放慢并留死区
        #    （不再每帧按 diff × 15 的暴力乘数锁头，也不要求 3px 极限对正）
        # ==========================================================
        print("   🧭 启动【空降校准】，分步把镜头带过去...")
        self._human_key('n')
        align_start = time.time()
        sky_aim = HumanAim(gain=0.7, deadzone=8.0, max_step=210.0,
                           latency=(0.16, 0.30), tick=(0.11, 0.22), noise=1.6)
        sky_sweep = HumanAim(gain=1.0, deadzone=0.0, max_step=85.0,
                             latency=(0.22, 0.42), tick=(0.24, 0.46), noise=2.5)
        aligned = 0
        while time.time() - align_start < 4.5:  # 像人一样多看两眼，最多 4.5 秒
            if self.check_interrupt():
                return False
            c_img, _ = self.capture_game_screen()
            if c_img is None:
                time.sleep(humanize.lognormal_delay(0.03, 0.3, 0.015, 0.06))
                continue
            tx = self.find_target_on_compass(c_img)
            now = time.monotonic()
            if tx is not None:
                diff_x = tx - center_x
                delta = sky_aim.update(diff_x, now)
                if delta:
                    self.rotate_mouse_raw(delta, 0)
                if abs(diff_x) <= 8:
                    aligned += 1
                    if aligned >= 2 and time.time() - align_start > 0.45:
                        print("   🎯 校准到位，准备开伞...")
                        break
                else:
                    aligned = 0
            else:
                aligned = 0
                delta = sky_sweep.update(90, now)
                if delta:
                    self.rotate_mouse_raw(delta, 0)
            time.sleep(humanize.lognormal_delay(0.04, 0.3, 0.02, 0.075))

        # 开伞点击：按真人轨迹移动后随机按住
        cx_screen = window_info['screen_pos'][0] + window_info['border'][0] + int(cw / 2)
        cy_screen = window_info['screen_pos'][1] + window_info['border'][1] + int(ch / 2)
        self._human_click(cx_screen, cy_screen)

        # 算出从开始校准到现在花了多少时间
        time_spent = time.time() - align_start
        if time_spent < 0.5:
            print(f"   ⏳ 校准太快(仅{time_spent:.1f}s)，等待出舱动画结束...")
            time.sleep(0.5 - time_spent)
        time.sleep(humanize.lognormal_delay(0.5, 0.25, 0.32, 0.8))
        # 飞行与地面不会同时执行，共用同一份持键记录，暂停、停止、改键均可释放。
        with self._input_lock:
            self._ensure_keys_released()
            self._ground_keys = dict.fromkeys(('w', 'shift', 'd'), False)
        try:
            landed = self._fly_to_landing(center_x)
        finally:
            with self._input_lock:
                self._ensure_keys_released()
                self._ground_keys = None
        if not landed or not self._wait_while_running(humanize.lognormal_delay(1.5, 0.2, 1.1, 2.0)):
            return False
        self.rotate_mouse_raw(0, int(-1680 * random.uniform(0.95, 1.05)),
                              duration=random.uniform(0.42, 0.56))
        if not self._wait_while_running(humanize.lognormal_delay(0.5, 0.25, 0.32, 0.8)):
            return False
        self._human_key('v')
        return self.running

    def _fly_to_landing(self, center_x):
        fly_start = time.time()

        fly_aim = HumanAim(gain=0.6, deadzone=10.0, max_step=140.0,
                           latency=(0.14, 0.26), tick=(0.12, 0.24), noise=1.5)
        fly_sweep = HumanAim(gain=1.0, deadzone=0.0, max_step=70.0,
                             latency=(0.22, 0.40), tick=(0.26, 0.50), noise=2.5)

        # 👇 2. 实时雷达平飞循环
        while time.time() - fly_start < 60:  # 设个60秒最大超时保护
            if self.is_paused:
                time.sleep(0.1)
                fly_start += 0.1
                continue
            if self.check_interrupt() or not self._ground_input_allowed():
                if self.is_paused and self.running:
                    continue
                return False
            self._set_ground_key('w', True)
            d_img, current_window_info = self.capture_game_screen()
            if not self.running:
                return False
            if self.is_paused:
                continue
            if self.handle_endgame(d_img, current_window_info, moving=True):
                return False

            # 空中航向：限速 + 死区 + 随机节奏，不再每帧硬甩
            tx = self.find_target_on_compass(d_img)
            now = time.monotonic()
            if tx is not None:
                delta = fly_aim.update(tx - center_x, now)
                if delta:
                    self.rotate_mouse_raw(delta, 0)
            else:
                delta = fly_sweep.update(80, now)
                if delta:
                    self.rotate_mouse_raw(delta, 0)

            # 👇 3. 核心：读取小地图测距，距离 <= 80px 跳出平飞循环
            dist = self.get_radar_distance(d_img)
            if dist is not None:
                if dist <= 80.0:
                    print(f"\n   🦅 雷达距离 {dist:.1f}px <= 80px！到达目标上空，立即执行垂直俯冲！")
                    break  # 打破平飞循环，进入下方的视角向下+俯冲阶段！
                else:
                    print(f"   ✈️ 空中平飞中... 当前雷达距离: {dist:.1f}px", end='\r')

            time.sleep(humanize.lognormal_delay(0.04, 0.3, 0.02, 0.075))

        # 把视角拉到最底（衔接后面的 shift+w 俯冲）
        self.rotate_mouse_raw(0, int(3750 * random.uniform(0.95, 1.05)),
                              duration=random.uniform(0.40, 0.54))
        dive_start = time.time()
        dive_aim = HumanAim(gain=0.55, deadzone=8.0, max_step=110.0,
                            latency=(0.14, 0.28), tick=(0.12, 0.24), noise=1.5)
        dive_sweep = HumanAim(gain=1.0, deadzone=0.0, max_step=65.0,
                              latency=(0.22, 0.42), tick=(0.26, 0.50), noise=2.5)

        gray_template = cv2.cvtColor(self.flying_ui_template, cv2.COLOR_BGR2GRAY)
        _, thresh_template = cv2.threshold(gray_template, 200, 255, cv2.THRESH_BINARY)
        has_seen_flying_ui = False
        lost_flying_ui_count = 0
        print("   🪂 进入俯冲阶段，8 秒后开始检测落地...")
        while time.time() - dive_start < 30:
            if self.is_paused:
                time.sleep(0.1)
                dive_start += 0.1
                continue
            if self.check_interrupt() or not self._ground_input_allowed():
                if self.is_paused and self.running:
                    continue
                return False
            self._set_ground_key('w', True)
            self._set_ground_key('shift', True)
            d_img, current_window_info = self.capture_game_screen()
            if not self.running:
                return False
            if self.is_paused:
                continue
            if d_img is None:
                time.sleep(humanize.lognormal_delay(0.05, 0.3, 0.025, 0.085))
                continue

            if self.handle_endgame(d_img, current_window_info, moving=True):
                return False

            # 复用已经二值化的飞行 UI 模板。
            dive_time = time.time() - dive_start
            if 8.0 < dive_time < 30.0:
                gray_screen = cv2.cvtColor(d_img, cv2.COLOR_BGR2GRAY)
                _, thresh_screen = cv2.threshold(gray_screen, 200, 255, cv2.THRESH_BINARY)

                # 2. 匹配度计算
                res = cv2.matchTemplate(thresh_screen, thresh_template, cv2.TM_CCOEFF_NORMED)
                _, conf_fly, _, _ = cv2.minMaxLoc(res)

                # 打印仪表盘 (加长空格防止覆盖残留)
                print(f"   🪂 俯冲 {dive_time:.1f}s | KM/H 匹配度: {conf_fly:.2f} (阈值:0.50)      ", end='\r',
                      flush=True)
                # 3. 消失判定逻辑 (阈值设为 0.50)
                if conf_fly > 0.42:
                    has_seen_flying_ui = True
                    lost_flying_ui_count = 0
                elif has_seen_flying_ui:
                    lost_flying_ui_count += 1
                    if lost_flying_ui_count >= 2:
                        print()  # 换行防覆盖
                        print("\n   🛬 【飞行计速器瞬间消失】！确认人物已双脚触地！")
                        print(f"   ⏱️ 极速打断俯冲，为您省下 {30.0 - dive_time:.1f} 秒！")
                        return True

            tx = self.find_target_on_compass(d_img)
            now = time.monotonic()
            if tx is not None:
                delta = dive_aim.update(tx - center_x, now)
                if delta:
                    self.rotate_mouse_raw(delta, 0)
            else:
                delta = dive_sweep.update(80, now)
                if delta:
                    self.rotate_mouse_raw(delta, 0)
            dist = self.get_radar_distance(d_img)
            self._set_ground_key('d', dist is not None and dist <= 20.0)
        print('未能在时限内确认落地，跳过地面任务。')
        return False

    def check_landing_bag(self):
        with self._input_lock:
            if not self._landing_pending:
                return
            scan = pydirectinput.KEYBOARD_MAPPING.get(self.bind_key('tab'))
            vk = ctypes.windll.user32.MapVirtualKeyW(scan, 1) if scan else 0
            if not vk or self._key_down(vk):
                self._landing_pending = False
                return
            scan = pydirectinput.KEYBOARD_MAPPING.get(self.bind_key('m'))
            vk = ctypes.windll.user32.MapVirtualKeyW(scan, 1) if scan else 0
            down = bool(vk and self._key_down(vk))
            if down and not self._landing_map_down:
                self._landing_map_open = not self._landing_map_open
            self._landing_map_down = down

    def _landing_tick(self, now):
        """在地面主循环串行点击，不另开鼠标线程；背包一旦打开本局永久取消。"""
        if not self._landing_pending or now < self._next_landing_click:
            return
        with self._input_lock:
            self.check_landing_bag()
            if (not self._landing_pending or self._landing_map_open or not self._ground_input_allowed() or cursor_visible()
                    or self._key_down(win32con.VK_LBUTTON) or self._key_down(win32con.VK_RBUTTON)):
                return
            self.human_click(move=False)
            self._next_landing_click = now + self.landing_interval

    def start_auto_run(self, window_info=None, *, training=False):
        import pydirectinput
        pydirectinput.FAILSAFE = False

        print("\n" + "=" * 60)
        print("🛠️ [实战完全体] 完美闭环：防闪烁原地罚站 + 动态偏航纠正")
        print("=" * 60)

        # 动态加载交互 UI 资源
        f_tmpl = self._load_img('F.png')
        self._next_full_f = 0.0

        doors = DoorPrompt(f_tmpl, self._load_img('door.png'), self._load_img('door2.png'))
        confirming_push = False
        door_retry_at = 0.
        push_attempts = 0
        route = LocalRoute()

        keys_pressed = {'w': False, 's': False, 'a': False, 'd': False, 'shift': False, 'ctrl': False, 'c': False}

        is_sprinting = False
        set_key = self._set_ground_key

        def stop_all():
            nonlocal is_sprinting
            route.reset()
            self._release_ground_keys()
            is_sprinting = False

        # ---- 类人镜头控制器（按用途分参数，各自维护节奏/死区/残余误差） ----
        compass_aim = HumanAim(gain=0.6, deadzone=9.0, max_step=190.0,
                               latency=(0.15, 0.28), tick=(0.11, 0.22), noise=1.5)
        compass_sweep = HumanAim(gain=1.0, deadzone=0.0, max_step=75.0,
                                 latency=(0.24, 0.46), tick=(0.28, 0.55), noise=2.5)
        visual_aim = HumanAim(gain=0.55, deadzone=7.0, max_step=120.0,
                              latency=(0.15, 0.28), tick=(0.11, 0.22), noise=1.2)
        glide_aim = HumanAim(gain=0.4, deadzone=6.0, max_step=42.0,
                             latency=(0.16, 0.30), tick=(0.12, 0.24), noise=0.8)
        door_aim = HumanAim(gain=0.6, deadzone=8.0, max_step=150.0,
                            latency=(0.15, 0.28), tick=(0.11, 0.22), noise=1.3)
        sweep_aim = HumanAim(gain=1.0, deadzone=0.0, max_step=60.0,
                             latency=(0.24, 0.46), tick=(0.28, 0.55), noise=2.5)

        def smooth_glide_mouse(diff_x):
            # 门框微调：限速 + 死区 + 随机节拍，不再每帧立刻按比例修正
            delta = glide_aim.update(diff_x, time.monotonic())
            if delta:
                self.rotate_mouse_raw(delta, 0, sway=False)

        def steer(aim, error):
            delta = aim.update(error, time.monotonic())
            if delta:
                self.rotate_mouse_raw(delta, 0)

        bot_state = "COMPASS_RUSH"
        entry = None
        circle_right = False

        last_action_log = ""
        self.last_ai_print = time.time()

        circle_start = 0
        last_circle_pause_time = time.time()

        global_last_seen_time = time.time()
        global_last_door_time = 0.0

        skew_dir = 'a'
        is_skew_locked = False
        last_aspect_ratio = 0.0
        has_aligned_door = False

        last_space_time = 0.0
        verify_count = 0

        last_afk_move_time = time.time()

        # 罗盘黄点记忆变量
        last_valid_tx_time = time.time()

        # 靶场没有自动跳伞标点。无标点只短探一次，不无限旋转或盲走。
        search_start = None
        search_step = 0
        next_status = 0.
        next_detection = 0.
        if training:
            print('靶场：立即识别厕所和门；有罗盘黄点时可导航，无黄点时短探后停步观察。')
            if not getattr(self, 'solo_enabled', False):
                print('靶场：未勾选「单排自动拾枪/开火」，不会自动开火。')
        else:
            print('地面导航：优先接近画面中的厕所和门，未发现建筑时跟随标点。')

        with self._input_lock:
            self._ensure_keys_released()
            self._ground_keys = keys_pressed
        try:
            if not self._ground_input_allowed():
                return
            solo = None
            single = getattr(self, 'solo_enabled', False)
            circle_runner = None if training else getattr(self, '_circle_runner', None)
            resource_walker = None if training else getattr(self, '_resource_walker', None)
            damage_runner = None if training else getattr(self, '_damage_runner', None)
            # 单排会立即开背包检查武器，不能在此之前插入无条件左键。
            self._landing_pending = not (training or single) and getattr(self, 'landing_click', False)
            self._landing_map_open = self._landing_map_down = False
            if self._landing_pending:
                self._next_landing_click = time.monotonic() + self.landing_interval
            while self.running:
                if self.is_paused:
                    stop_all()
                    if entry or bot_state == 'VERIFY_DOOR':
                        entry = None
                        bot_state = 'COMPASS_RUSH'
                        confirming_push = False
                    time.sleep(.1)
                    continue

                if self.check_interrupt():
                    print("\n\n🛑 接收到强行中断指令！切断引擎！")
                    break

                if not self._ground_input_allowed():
                    continue
                if bot_state == 'VERIFY_DOOR':
                    time.sleep(humanize.lognormal_delay(0.1, 0.3, 0.06, 0.18))
                captured_at = time.monotonic()
                game_img, current_window_info = self.capture_game_screen()
                if not self._ground_input_allowed():
                    continue
                if game_img is None:
                    if entry or bot_state == 'VERIFY_DOOR':
                        entry, bot_state, confirming_push = None, 'COMPASS_RUSH', False
                    if solo:
                        solo.previous = None
                    stop_all()
                    time.sleep(0.05)
                    continue
                current_f_score = 0.0

                if self.handle_endgame(game_img, current_window_info, moving=True):
                    self.has_marked_this_match = False
                    stop_all()
                    break

                # 跑圈：只在非靶场、没有打开背包/菜单/鼠标时，按间隔检查一次安全区。
                if circle_runner is not None and not cursor_visible():
                    try:
                        if circle_runner.tick(captured_at):
                            stop_all()
                            entry = None
                            bot_state = 'COMPASS_RUSH'
                            last_valid_tx_time = time.time()
                            continue
                    except Exception as exc:
                        print(f'跑圈流程异常，已跳过本轮：{exc}')
                        circle_runner.next_check = captured_at + circle_runner.interval

                # 补点：地面阶段按间隔走下一个未执行的资源点（空包/强制补点）。
                if resource_walker is not None and not cursor_visible():
                    try:
                        if resource_walker.tick(captured_at):
                            stop_all()
                            entry = None
                            bot_state = 'COMPASS_RUSH'
                            last_valid_tx_time = time.time()
                            continue
                    except Exception as exc:
                        print(f'补点流程异常，已跳过本轮：{exc}')
                        resource_walker.next_check = captured_at + resource_walker.interval

                # 打伤害：开启后在安全空档按间隔扫描目标并点射。
                if damage_runner is not None and not cursor_visible():
                    try:
                        if damage_runner.tick(captured_at, game_img):
                            stop_all()
                            entry = None
                            bot_state = 'COMPASS_RUSH'
                            last_valid_tx_time = time.time()
                            continue
                    except Exception as exc:
                        print(f'打伤害流程异常，已跳过本轮：{exc}')
                        damage_runner.next_scan = captured_at + damage_runner.scan_interval

                if self._landing_pending and bot_state == 'ITEM_PICKUP':
                    self._landing_pending = False
                if (training or single or self._landing_pending or entry or bot_state in ('VERIFY_DOOR', 'ITEM_PICKUP')) and cursor_visible():
                    if entry or bot_state == 'VERIFY_DOOR':
                        entry, bot_state, confirming_push = None, 'COMPASS_RUSH', False
                    stop_all()
                    solo = None
                    if captured_at >= next_status:
                        print('地面：检测到鼠标光标，请关闭背包、地图或菜单。')
                        next_status = captured_at + 4
                    time.sleep(.08)
                    continue
                # 推门提示优先于背包、目标对齐及物品冷却。只在连续两帧读到推门时操作。
                prompt = None if bot_state in ('ITEM_PICKUP', 'AFK') else doors.read(game_img)
                if entry is not None:
                    action = entry.update(prompt, time.monotonic())
                    if action == 'walk':
                        set_key('w', True)
                    else:
                        stop_all()
                    if action in ('cancel', 'retry'):
                        entry = None
                        bot_state = 'COMPASS_RUSH'
                    elif action == 'turn':
                        # 每段转身后重新截图，看到关门提示就不再转。
                        self.rotate_mouse_raw(750, 0, duration=.23, sway=False)
                    elif action == 'close':
                        if self._ground_interact():
                            print('连续确认「关闭门」，已按交互键，等待核验。')
                    elif action in ('closed', 'loot'):
                        print('已看到推门提示，准备搜物资。' if action == 'closed' else
                              '未能确认关门，不再盲按交互键，检查附近物资。')
                        entry = None
                        bot_state = 'ITEM_PICKUP'
                    time.sleep(.04)
                    continue
                if prompt == 'close' and bot_state != 'VERIFY_DOOR':
                    stop_all()
                    if solo:
                        solo.previous = None
                    approaching = bot_state in ('RUNNING', 'CIRCLING', 'APPROACH_DOOR')
                    entry = DoorEntry(time.monotonic(), approaching=approaching)
                    continue
                if prompt != 'push' and bot_state != 'ITEM_PICKUP':
                    push_attempts = 0
                if prompt == 'push' and bot_state != 'VERIFY_DOOR':
                    stop_all()
                    if solo:
                        solo.previous = None
                    if time.monotonic() < door_retry_at:
                        time.sleep(.06)
                        continue
                    if push_attempts >= 2:
                        print('两次交互后仍提示推门，已暂停，请检查交互键或位置。')
                        push_attempts = 0
                        if self.running and not self.is_paused:
                            self.toggle_pause()
                        continue
                    confirming_push = True
                    bot_state = 'VERIFY_DOOR'
                    verify_count = 1
                    continue
                self._observe_frame(game_img)
                if self._landing_pending and bot_state not in ('VERIFY_DOOR', 'ITEM_PICKUP', 'AFK'):
                    self._landing_tick(captured_at)
                if single:
                    observer = self.observer
                    if not observer or observer.stop.is_set():
                        stop_all()
                        solo = None
                        time.sleep(.08)
                        continue
                    if (solo is None or solo.observer is not observer) and bot_state != 'VERIFY_DOOR':
                        stop_all()
                        solo = SoloPlay(self, observer)
                        if bot_state == 'ITEM_PICKUP':
                            continue
                        solo.loot()
                        if not solo.weapon:
                            # 落地第一次检查为空，不屏蔽随后沿途遇到的物品提示。
                            solo.next_loot = 0.
                        continue
                    if bot_state in ('VERIFY_DOOR', 'ITEM_PICKUP'):
                        if solo:
                            solo.previous = None
                    elif (solo.weapon or self.observe_enabled) and captured_at >= next_detection:
                        people = observer.detect(game_img, captured_at)
                        if not solo.active():
                            continue
                        if time.monotonic() - captured_at > .32:
                            # 不对过期帧操作；留出时间用新画面导航。
                            solo.previous = None
                            stop_all()
                            next_detection = time.monotonic() + .5
                            if captured_at >= next_status:
                                print('人物识别用时超过 320ms，跳过旧画面，优先导航。')
                                next_status = time.monotonic() + 4
                            continue
                        if training and solo.weapon and captured_at >= next_status:
                            print(f'靶场：已确认 {solo.weapon[1]}，本帧人物候选 {len(people)}；需连续确认并对准才点射。')
                            next_status = captured_at + 4
                        if solo.engage(people, game_img.shape, captured_at, stop_all):
                            time.sleep(.025)
                            continue
                h, w = game_img.shape[:2]
                center_x = w / 2

                # 全局智能 F 交互拦截器
                # ==========================================
                if bot_state not in ["VERIFY_DOOR", "ITEM_PICKUP", "AFK"]:
                    ignore_f = False
                    if bot_state in ["RUNNING", "CIRCLING"]:
                        if time.time() - global_last_door_time > 3:
                            ignore_f = True

                    if bot_state == "APPROACH_DOOR" and not has_aligned_door:
                        ignore_f = True
                    if solo and time.monotonic() < solo.next_loot and bot_state != 'APPROACH_DOOR':
                        ignore_f = True
                    elif solo and not solo.weapon and bot_state != 'APPROACH_DOOR':
                        ignore_f = False
                    if not ignore_f and prompt != 'close':
                        current_f_score = self._interaction_score(game_img, f_tmpl)
                    if current_f_score > 0.72:
                        print(f"\n✋ 触发物理交互 [F]！(置信度: {current_f_score:.2f}) 强行打断动作，进入核验！")
                        stop_all()
                        bot_state = "VERIFY_DOOR"
                        confirming_push = False
                        verify_count = 1
                        continue
                # ==========================================
                # YOLO 视觉逻辑
                # ==========================================
                toilet_box, valid_door_box = None, None

                if self.yolo_model is not None and bot_state not in ["VERIFY_DOOR", "ITEM_PICKUP", "AFK"]:
                    toilet_boxes, door_boxes = [], []
                    boxes = list(self._detections(game_img))
                    if self.observer is not None:
                        self.observer.note_scene(boxes, w)
                    for x1, y1, x2, y2, conf_val, cls_id in boxes:
                        tx, ty, th, tw = (x1 + x2) / 2, (y1 + y2) / 2, y2 - y1, x2 - x1
                        if tx > w * 0.8 and ty > h * 0.6: continue
                        if cls_id == getattr(self, 'toilet_class_id', 0) and conf_val > 0.55:
                            if th > h * 0.04 or tw > w * 0.04:
                                toilet_boxes.append({'x': tx, 'y': ty, 'h': th, 'w': tw})
                        elif cls_id == getattr(self, 'door_class_id', 1) and conf_val > 0.55:
                            if th > h * 0.1:
                                # 🚀 新增拦截：绕桩状态下，无视偏差大于 300 的边缘大门
                                if bot_state == "CIRCLING" and abs(tx - center_x) > 300:
                                    continue
                                door_boxes.append({'x': tx, 'y': ty, 'h': th, 'w': tw})

                    toilet_box = max(toilet_boxes, key=lambda b: b['w'] * b['h']) if toilet_boxes else None
                    valid_door_box = max(door_boxes, key=lambda b: b['w'] * b['h']) if door_boxes else None

                    if bot_state == "COMPASS_RUSH" and toilet_box and not valid_door_box:
                        if abs(toilet_box['x'] - center_x) > 800:
                            toilet_box = None

                target_focus = valid_door_box if valid_door_box else toilet_box

                if valid_door_box: global_last_door_time = time.time()

                if target_focus:
                    search_start = None
                    global_last_seen_time = time.time()
                    curr_t = time.time()
                    t_name = "大门" if valid_door_box else "厕所"

                    if curr_t - self.last_ai_print > 1.0:
                        print(f"   👁️ AI视觉: 捕获[{t_name}] (高度:{target_focus['h']:.1f}, 偏差X:{target_focus['x'] - center_x:.1f})")
                        self.last_ai_print = curr_t

                    if bot_state == "COMPASS_RUSH":
                        print(f"\n🎯 [视觉接管] 奔袭途中发现 [{t_name}]！切入突击模式...")
                        stop_all()

                        bot_state = "APPROACH_DOOR" if valid_door_box else "RUNNING"
                        is_skew_locked = False
                        last_aspect_ratio = 0.0
                        has_aligned_door = False
                        last_action_log = ""
                        global_last_seen_time = time.time()
                        continue

                # ==========================================
                # 🔄 状态机：导航与动作执行
                # ==========================================

                if bot_state in ('COMPASS_RUSH', 'RUNNING'):
                    # 每帧重新看门、人物和停止信号；绕行不是阻塞式按键序列。
                    action = route.update(game_img, time.monotonic(), keys_pressed['w'] and is_sprinting)
                    if action == 'vault':
                        print('跑图：前进时背景持续静止，尝试翻越。')
                        self._ground_press('space')
                        continue
                    if action in ('a', 'd'):
                        if not keys_pressed[action]:
                            print('跑图：仍受阻，向左绕行。' if action == 'a' else '跑图：仍受阻，向右绕行。')
                        set_key('shift', False)
                        set_key(action, True)
                        time.sleep(.035)
                        continue
                    if action == 'resume':
                        set_key('a', False)
                        set_key('d', False)
                        set_key('shift', True)
                        continue
                    if action == 'blocked':
                        stop_all()
                        print('跑图：翻越和两侧绕行都失败，已暂停，请调整方向后按 HOME。')
                        if self.running and not self.is_paused:
                            self.toggle_pause()
                        continue

                if bot_state == "COMPASS_RUSH":
                    # 只在没有视觉目标时用标点引导，距离不再否决建筑或触发强制掉头。
                    dist = None if training else self.get_radar_distance(game_img)
                    tx_compass = self.find_target_on_compass(game_img)
                    if tx_compass is not None:
                        search_start = None
                        last_valid_tx_time = time.time()

                        diff_x = tx_compass - center_x

                        # 类人转向：按误差大小进入不同速度档，但每档都受反应延迟、
                        # 每拍最大位移和死区约束，不再每帧用乘法系数一把甩过去
                        near_zone = dist is not None and dist <= 25.0
                        if near_zone:
                            compass_aim.gain = 0.38
                            compass_aim.max_step = 55.0
                        else:
                            compass_aim.gain = 0.6
                            compass_aim.max_step = 190.0
                        steer(compass_aim, diff_x)

                        if dist is not None and dist <= 30.0 and abs(diff_x) > 60:
                            # 靠近标点时先对准，避免无依据地起跳或左右移动。
                            stop_all()
                        else:
                            set_key('ctrl', False)
                            set_key('w', True)
                            set_key('shift', True)
                            is_sprinting = True

                    elif training:
                        now = time.monotonic()
                        if search_start is None:
                            stop_all()
                            search_start, search_step = now, 0
                            print('靶场：未识别到黄点、厕所或门，前进 1.2 秒后左右查看。')
                        elapsed = now - search_start
                        if elapsed < 1.2:
                            set_key('w', True)
                            set_key('shift', True)
                            is_sprinting = True
                        else:
                            stop_all()
                            # 每步之间让主循环重新截图；左右各看一次，再回正。
                            turns = (220, -440, 220)
                            if search_step < len(turns) and elapsed >= 1.2 + .55 * search_step:
                                self.rotate_mouse_raw(turns[search_step], 0, sway=False)
                                search_step += 1
                            elif search_step == len(turns):
                                print('靶场：短探结束，停步继续识别。请将目标转入视野，或在前方标黄点。')
                                search_step += 1
                        time.sleep(.04)
                    else:
                        time_since_last_seen = time.time() - last_valid_tx_time

                        if time_since_last_seen < 1.0:
                            if not is_sprinting:
                                set_key('w', True)
                                set_key('shift', True)
                                is_sprinting = True
                        else:
                            stop_all()
                            # 找不到黄点：按人的速度小步扫视，而不是固定速度大风车
                            compass_sweep.max_step = 40.0 if (dist is not None and dist <= 25.0) else 85.0
                            steer(compass_sweep, 70)

                elif bot_state == "RUNNING":
                    if valid_door_box:
                        print("\n🚪 发现大门！切入最高优先级进门状态！")
                        stop_all()
                        bot_state = "APPROACH_DOOR"
                        is_skew_locked = False
                        last_aspect_ratio = 0.0
                        has_aligned_door = False
                        last_action_log = ""
                        continue
                    if toilet_box:
                        circle_right = toilet_box['x'] >= center_x
                        self.last_known_toilet_h = toilet_box['h']
                    if not toilet_box:
                        if time.time() - global_last_seen_time > 3.0:
                            last_h = getattr(self, 'last_known_toilet_h', 0)
                            if last_h > h * 0.45:
                                print("\n🧱 贴脸导致视野丢失！战术后退定距绕桩...")
                                stop_all()
                                set_key('s', True)
                                time.sleep(1.5)
                                set_key('s', False)
                                bot_state = "CIRCLING"
                                circle_start = time.time()
                                last_circle_pause_time = time.time()
                                last_action_log = ""
                                continue
                            else:
                                print("\n⚠️ 突击视野彻底丢失超 1.5s！退回罗盘奔袭...")
                                stop_all()
                                bot_state = "COMPASS_RUSH"
                                continue
                        else:
                            last_h = getattr(self, 'last_known_toilet_h', 0)
                            if last_h < h * 0.35:
                                if last_action_log != "BLIND_RUSH_FAR":
                                    print("   👀 远距离视野闪断！保持惯性狂奔冲刺...")
                                    last_action_log = "BLIND_RUSH_FAR"

                                if not is_sprinting or keys_pressed['ctrl']:
                                    set_key('ctrl', False)
                                    set_key('w', False)  
                                    time.sleep(humanize.lognormal_delay(0.03, 0.35, 0.012, 0.07))
                                    set_key('shift', True)
                                    set_key('w', True)
                                    is_sprinting = True
                            else:
                                if last_action_log != "BLIND_TOUCH_CLOSE":
                                    print("   👀 近战视野死角！保持记忆慢速盲摸...")
                                    last_action_log = "BLIND_TOUCH_CLOSE"
                                set_key('shift', False)
                                set_key('ctrl', True)
                                set_key('w', True)
                                is_sprinting = False
                            continue  
                    diff_x = toilet_box['x'] - center_x
                    if abs(diff_x) > 100.0:
                        if last_action_log != "VISUAL_ADJUST":
                            print(f"\n🛑 厕所偏离(偏差:{diff_x:.1f})！刹车纯视觉对正！")
                            stop_all()
                            last_action_log = "VISUAL_ADJUST"
                        steer(visual_aim, diff_x)
                    else:
                        toilet_ratio = toilet_box['h'] / h

                        if valid_door_box:
                            set_key('shift', False)
                            set_key('ctrl', True)
                            set_key('w', True)
                            if last_action_log != "FORCE_BRAKE":
                                print("   🚨 发现门框反光！紧急降速至静步...")
                                last_action_log = "FORCE_BRAKE"

                        elif toilet_ratio < 0.25:
                            set_key('ctrl', False)
                            set_key('w', True)
                            set_key('shift', True)
                            is_sprinting = True
                            if last_action_log != "GEAR_3":
                                print('目标尚远，疾跑接近。')
                                last_action_log = 'GEAR_3'
                        elif toilet_ratio < 0.45:
                            if is_sprinting or not keys_pressed['ctrl']:
                                set_key('shift', False)
                                set_key('w', False)  
                                time.sleep(humanize.lognormal_delay(0.03, 0.35, 0.012, 0.07))
                                set_key('ctrl', True)
                                set_key('w', True)
                                is_sprinting = False
                            else:
                                set_key('ctrl', True)
                                set_key('w', True)

                            if last_action_log != "GEAR_2":
                                print("   🚶 接近雷区(二档)，切入 Ctrl+W 静步索敌...")
                                last_action_log = "GEAR_2"
                        else:
                            if is_sprinting or not keys_pressed['ctrl']:
                                set_key('shift', False)
                                set_key('w', False) 
                                time.sleep(humanize.lognormal_delay(0.03, 0.35, 0.012, 0.07))
                                set_key('ctrl', True)
                                set_key('w', True)
                                is_sprinting = False
                            else:
                                set_key('ctrl', True)
                                set_key('w', True)
                            if last_action_log != "GEAR_1":
                                print("   🛑 贴脸缓冲(一档)！防撞死漏门模式...")
                                last_action_log = "GEAR_1"
                        
                        steer(visual_aim, diff_x)

                    if toilet_box['h'] > h * 0.60:
                        if time.time() - global_last_door_time > humanize.lognormal_delay(1.5, 0.3, 0.9, 2.4):
                            print("\n🧱 厕所糊脸且无大门！战术后退定距绕桩...")
                            stop_all()
                            set_key('s', True)
                            time.sleep(humanize.lognormal_delay(1.5, 0.25, 1.0, 2.2))
                            set_key('s', False)
                            bot_state = "CIRCLING"
                            circle_start = time.time()
                            last_circle_pause_time = time.time()
                            last_action_log = ""
                            continue

                elif bot_state == "CIRCLING":

                    if not toilet_box and not valid_door_box:
                        print("\n⚠️ 绕桩时丢失所有目标(无厕所无门)！强制退回罗盘！")
                        stop_all()
                        bot_state = "COMPASS_RUSH"
                        continue

                    if valid_door_box:
                        print("\n🚪 绕桩锁定大门！刹车切入大门突击！")
                        stop_all()
                        bot_state = "APPROACH_DOOR"
                        is_skew_locked = False
                        last_aspect_ratio = 0.0
                        has_aligned_door = False
                        last_action_log = ""
                        continue

                    if time.time() - last_circle_pause_time > 4.0:
                        stop_all()
                        for _ in range(12):
                            if self.is_paused: time.sleep(0.1); continue
                            if self.check_interrupt(): break
                            c_img, _ = self.capture_game_screen()
                            if c_img is None: continue
                            
                            t_cx = None
                            found_door_in_pause = False
                            for x1, _, x2, _, conf_val, cls_id in self._detections(c_img):
                                if cls_id == getattr(self, 'door_class_id', 1) and conf_val > 0.4:
                                    door_cx = (x1 + x2) / 2
                                    if abs(door_cx - center_x) > 300:
                                        continue
                                    found_door_in_pause = True
                                    break
                                if cls_id == getattr(self, 'toilet_class_id', 0) and conf_val > 0.7:
                                    t_cx = (x1 + x2) / 2
                                    
                            if found_door_in_pause:
                                print("\n👀 [防漏门] 绕桩停顿校准时瞥见大门！紧急打断校准！")
                                break

                            now = time.monotonic()
                            if t_cx is not None:
                                delta = visual_aim.update(t_cx - center_x, now)
                                if delta:
                                    self.rotate_mouse_raw(delta, 0)
                                if abs(t_cx - center_x) < 30:
                                    break
                            else:
                                delta = sweep_aim.update(60, now)
                                if delta:
                                    self.rotate_mouse_raw(delta, 0)
                            time.sleep(humanize.lognormal_delay(0.04, 0.3, 0.02, 0.08))
                        last_circle_pause_time = time.time()
                    else:
                        # ==========================================
                        # 🚀 智能导航绕桩 (向心寻路引擎)
                        # ==========================================
                        # 沿同一侧绕建筑找门，避免罗盘黄点跳动导致来回横移。
                        if circle_right:
                            set_key('a', False)
                            set_key('d', True)
                            circle_dir_log = "[D向右]"
                        else:
                            set_key('d', False)
                            set_key('a', True)
                            circle_dir_log = "[A向左]"
                        if is_sprinting:
                            set_key('shift', False)
                            is_sprinting = False
                        if toilet_box:
                            steer(visual_aim, toilet_box['x'] - center_x)
                            box_ratio = toilet_box['h'] / h

                            if box_ratio < 0.40:
                                set_key('w', True)
                                set_key('s', False)
                                if last_action_log != "CIRCLE_IN":
                                    print(f"   🔄 绕桩偏远 {circle_dir_log} (比例:{box_ratio:.2f})，按住 W 向心切入...")
                                    last_action_log = "CIRCLE_IN"
                            elif box_ratio > 0.55:
                                set_key('w', False)
                                set_key('s', True)
                                if last_action_log != "CIRCLE_OUT":
                                    print(f"   🔄 绕桩贴脸 {circle_dir_log} (比例:{box_ratio:.2f})，按住 S 向外拉开...")
                                    last_action_log = "CIRCLE_OUT"
                            else:
                                set_key('w', False)
                                set_key('s', False)
                                if last_action_log != "CIRCLE_PERFECT":
                                    print(f"   🔄 黄金距离绕桩中 {circle_dir_log} (比例:{box_ratio:.2f})...")
                                    last_action_log = "CIRCLE_PERFECT"

                    if time.time() - circle_start > 30.0:
                        print("\n⚠️ 绕桩超过15秒未发现门，强行切回罗盘带离...")
                        stop_all()
                        bot_state = "COMPASS_RUSH"

                elif bot_state == "APPROACH_DOOR":
                    if last_action_log == "":
                        self.door_height_reached = False

                    if not valid_door_box:
                        time_since_lost = time.time() - global_last_door_time

                        if time_since_lost < 1:
                            if last_action_log != "BLIND_RUSH":
                                print("\n⚠️ 贴脸大门视野闪断！保持 Ctrl+W 惯坚盲进！")
                                last_action_log = "BLIND_RUSH"
                            set_key('shift', False)
                            set_key('a', False)
                            set_key('d', False)
                            set_key('ctrl', True)
                            set_key('w', True)
                        elif time_since_lost < 2.2:
                            stop_all()
                            if last_action_log != "WAIT_DOOR":
                                print("   ⏳ 视野闪断超1.5秒，原地等待扫描F...")
                                last_action_log = "WAIT_DOOR"
                        else:
                            stop_all()
                            print("\n⚠️ 彻底丢失大门超 3.5s！(超时触发)")
                            self.door_height_reached = False 
                            if toilet_box:
                                print("   🔄 视野内存在厕所，平滑降级为【厕所突击】(RUNNING)...")
                                bot_state = "RUNNING"
                            else:
                                print("   🧭 视野内无厕所/大门，彻底退回【罗盘奔袭】...")
                                bot_state = "COMPASS_RUSH"

                            last_action_log = ""
                            continue
                    else:
                        diff_door = valid_door_box['x'] - center_x
                        door_h = valid_door_box['h']  
                        aspect_ratio = valid_door_box['w'] / door_h  
                        
                        if door_h >= 225:
                            self.door_height_reached = True
                        has_reached_height = getattr(self, 'door_height_reached', False)
                        # 🚨 核心修复1：防暴毙急刹车！
                        # 如果门在屏幕极度边缘（偏差>180），坚决不准按 W 往前盲走！
                        # 必须松开所有移动键，专心把头转正！
                        dynamic_brake_limit = 400 if aspect_ratio < 0.45 else 180
                        if abs(diff_door) > dynamic_brake_limit:
                            if last_action_log != "DOOR_ADJUST":
                                print(
                                    f"\n   🛑 大门严重偏离(偏差:{diff_door:.1f} > 阈值{dynamic_brake_limit})！急刹车专心转正！")
                                last_action_log = "DOOR_ADJUST"
                            stop_all()  # 松开所有按键，踩死刹车！
                            steer(door_aim, diff_door)  # 分拍把头带回正，不再一帧甩满
                            continue

                        if not has_reached_height and aspect_ratio < 0.45:
                            set_key('a', False)
                            set_key('d', False)
                            set_key('shift', False)
                            set_key('ctrl', True)
                            set_key('w', True)
                            if last_action_log != "APPROACH_FAR":
                                print(f"\n   🚶 大门尚远 (高度:{door_h:.1f} < 200px)，保持 Ctrl+W 直线逼近...")
                                last_action_log = "APPROACH_FAR"
                            smooth_glide_mouse(diff_door)
                            continue

                        if aspect_ratio >= 0.45:
                            # if door_h < 500:
                            #     has_aligned_door = True
                            if abs(diff_door) <= 200:
                                has_aligned_door = True

                        if not has_aligned_door:
                            set_key('w', False)
                            set_key('shift', False)
                            set_key('ctrl', True)
                            # if last_aspect_ratio == 0.0:
                            #     last_aspect_ratio = aspect_ratio
                            #     ratio_check_time = time.time()
                            # if 'start_check_door_x' not in locals() or last_aspect_ratio == 0.0:
                            #     start_check_door_x = valid_door_box['x']

                            # 👇 核心修复：把所有“前世记忆”捆绑在一起，强制物理清洗！
                            if last_aspect_ratio == 0.0:
                                last_aspect_ratio = aspect_ratio
                                start_check_door_x = valid_door_box['x']  # 1. 强制刷新起点坐标，防瞬间百像素漂移

                                # ==========================================================
                                # 🚀 绝活：利用偏心率“看一眼”决定初始方向，彻底告别盲猜 A！
                                # ==========================================================
                                if toilet_box:
                                    eccentricity = (valid_door_box['x'] - toilet_box['x']) / toilet_box['w']
                                    # 黄金中心点大约在 0.19 左右
                                    if eccentricity > 0.19:
                                        skew_dir = 'd'
                                        print(
                                            f"   👁️ [精准起步] 偏心率 {eccentricity:.3f} (大门偏右) -> 起步方向锁定为 [D]")
                                    else:
                                        skew_dir = 'a'
                                        print(
                                            f"   👁️ [精准起步] 偏心率 {eccentricity:.3f} (大门偏左) -> 起步方向锁定为 [A]")
                                else:
                                    skew_dir = 'a'  # 万一极其贴脸没看到外墙，兜底盲猜 A
                                    print("   👁️ [精准起步] 视野无厕所外框，兜底盲猜起步 [A]")
                                # ==========================================================


                            door_moved_dist = abs(valid_door_box['x'] - start_check_door_x)
                            if door_moved_dist > 100.0:
                                if not is_skew_locked and aspect_ratio < last_aspect_ratio - 0.02:
                                    skew_dir = 'd' if skew_dir == 'a' else 'a'
                                    is_skew_locked = True
                                    print(f"   🔄 [位移结算] 比例下降！方向错误！永久锁定方向至 [{skew_dir.upper()}]！")
                                elif not is_skew_locked:
                                    is_skew_locked = True
                                start_check_door_x = valid_door_box['x']
                                last_aspect_ratio = aspect_ratio

                            lock_status = "(已锁死)" if is_skew_locked else "(探测中)"
                            if last_action_log != "MOVE_ADJUST":
                                print(f"\n   [首要任务] 📐调整比例(当前:{aspect_ratio:.2f} < 0.45) -> Ctrl + [{skew_dir.upper()}] {lock_status}")
                                last_action_log = "MOVE_ADJUST"

                            anti_dir = 'd' if skew_dir == 'a' else 'a'

                            if abs(diff_door) > 200:
                                set_key(anti_dir, False)
                                set_key(skew_dir, False) 
                                smooth_glide_mouse(diff_door)

                            else:
                                set_key(anti_dir, False)
                                set_key(skew_dir, True) 
                                if time.time() - last_space_time > 4:
                                    self._ground_press('space')
                                    last_space_time = time.time()
                                smooth_glide_mouse(diff_door)
                        else:
                            set_key('a', False)
                            set_key('d', False)
                            set_key('shift', False)
                            set_key('ctrl', True)
                            set_key('w', True)
                            
                            if last_action_log != "CHARGE_WALK":
                                print("\n   [贴脸吸附] 🎯已达标，死冲模式触发！ -> 保持 Ctrl+W 极速修正偏差！")
                                last_action_log = "CHARGE_WALK"

                            smooth_glide_mouse(diff_door)
                elif bot_state == "VERIFY_DOOR":
                    found_door = prompt == 'push'
                    if confirming_push != found_door or prompt == 'close':
                        # 提示消失或从推门变成关闭门，不能再按一次 F 或误进拾取状态。
                        confirming_push = False
                        stop_all()
                        bot_state = 'COMPASS_RUSH'
                        continue
                    score_f = self._interaction_score(game_img, f_tmpl, verify=True) if not found_door else 0.
                    found_f = found_door or score_f > .72
                    if found_f:
                        verify_count += 1
                        if verify_count >= 2:
                            # 看到可交互提示后先停顿一段像人一样的反应时间，再按 F
                            self._human_react()
                            if found_door:
                                print('连续确认推门提示，按交互键开门。')
                                confirming_push = False
                                door_retry_at = time.monotonic() + 1.5
                                if not self._ground_interact():
                                    continue
                                push_attempts += 1
                                time.sleep(humanize.lognormal_delay(0.4, 0.25, 0.25, 0.7))
                                entry = DoorEntry(time.monotonic(), pushed=True)
                                bot_state = 'COMPASS_RUSH'
                            elif solo:
                                if time.monotonic() >= solo.next_loot:
                                    solo.loot()
                                bot_state = "COMPASS_RUSH"
                            else:
                                print(f"   📦 核验为【物资】！(F:{score_f:.2f}, 无门) 直接按 F 拾取！")
                                if not self._ground_interact():
                                    continue
                                time.sleep(humanize.lognormal_delay(0.2, 0.3, 0.12, 0.36))
                                bot_state = "COMPASS_RUSH"
                    else:
                        print(f"   ⚠️ F 提示闪断或误报 (F置信度:{score_f:.2f})，退回罗盘奔袭...")
                        self._ground_press_twice('s')
                        stop_all()
                        bot_state = "COMPASS_RUSH"

                elif bot_state == "ITEM_PICKUP":
                    stop_all()
                    if not self._ground_input_allowed() or cursor_visible():
                        continue
                    print('门口操作结束，检查附近物资。')
                    if solo:
                        # 进屋后重新检查附近列表，不受落地时的拾取冷却影响。
                        solo.loot()
                    else:
                        self._ground_press('tab')
                        if not self._wait_while_running(.85) or not self._ground_input_allowed():
                            continue
                        if cursor_visible():
                            self.pickup_all_items_in_tab(current_window_info)
                            if self._ground_input_allowed() and cursor_visible():
                                self._ground_press('tab')
                    # 没搜到枪也不重追黄点或把门再次打开。
                    last_afk_move_time = time.time()
                    self.next_afk_action_time = 0.
                    bot_state = 'AFK'

                elif bot_state == "AFK":
                    next_afk = getattr(self, 'next_afk_action_time', 0.0)
                    if next_afk == 0.0:
                        next_afk = last_afk_move_time + humanize.lognormal_delay(20.0, 0.3, 11.0, 35.0)
                        self.next_afk_action_time = next_afk
                    if time.time() > next_afk:
                        if random.random() > 0.7:
                            self.rotate_mouse_raw(random.choice([-1, 1]) * random.randint(8, 32), 0)
                        else:
                            k = random.choice(['a', 'd'])
                            set_key(k, True)
                            time.sleep(humanize.lognormal_delay(0.05, 0.4, 0.015, 0.14))
                            set_key(k, False)
                        last_afk_move_time = time.time()
                        self.next_afk_action_time = last_afk_move_time + humanize.lognormal_delay(20.0, 0.3, 11.0, 35.0)
                    time.sleep(.08 if solo else humanize.lognormal_delay(1.0, 0.3, 0.4, 1.8))

            # 循环退出后只做清理，不再切换前台、点击或重新校准。
        finally:
            self._landing_pending = False
            self._landing_map_open = self._landing_map_down = False
            self._cancel_observer()
            with self._input_lock:
                stop_all()
            self._close_observer()
            with self._input_lock:
                if any(keys_pressed.values()):
                    self.running = False
                    raise RuntimeError('地面任务结束，部分按键未能释放，请检查键盘状态。')
                else:
                    self._ground_keys = None
                    print('地面任务结束，移动键已释放。')

    def _lobby_side_tasks(self, game_img, window_info, now):
        """大厅里的附带流程：每日补给（到点且当天没领）→ 开局设置（模式/人称/队伍/地图）。

        返回 True 表示可以继续点击开始匹配；False 表示本轮已处理完其余动作，
        需要回到主循环重新截图（避免拿旧画面坐标继续点开始）。
        """
        strategy = getattr(self, 'strategy', None)
        if strategy is None:
            return True
        # 1) 每日补给：每轮大厅只尝试一次；成功/失败都记下，避免循环卡死。
        if not getattr(self, '_daily_done_this_match', False):
            try:
                outcome = self._daily_runner.maybe_claim()
            except Exception as exc:
                print(f'每日补给流程异常，已跳过：{exc}')
                outcome = 'aborted'
            if outcome not in ('skipped', 'aborted'):
                print(f'每日补给：{outcome}')
                self._daily_done_this_match = True
                return False
        # 2) 开局设置：每次回到大厅、点开始前执行一次。
        if not getattr(self, '_prestart_done', False):
            try:
                done = self._prestart.run(window_info)
            except Exception as exc:
                print(f'开局设置异常，已跳过：{exc}')
                done = False
            if done:
                self._prestart_done = True
                return False
        return True

    def _allow_match(self):
        # 只有回到大厅才结算一次，重复弹窗及重复识别大厅都不会多计。
        allowed = self.damage_gate.finish()
        if getattr(self, 'stop_after_match', False):
            print('定时停止：已回到大厅，不再开始下一局。')
            self.request_stop()
            return False
        if allowed:
            return True
        print('本组 5 局均未确认正伤害。已停止匹配，请手动打出伤害后点击“复核结算”。')
        self.request_stop()
        return False

    def run(self):
        if self.damage_gate.state.blocked:
            self._allow_match()
            return
        self._tracking_damage = True
        self._match_requested = False
        try:
            self._run_auto()
        finally:
            self._tracking_damage = False

    def _run_auto(self):
        print("\n" + "=" * 60)
        print("🎮 绝地求生 自动匹配挂机引擎启动")
        print("=" * 60)
        # 🛡️ 新增：启动安全锁，清空桌面防误点！
        print("🛡️ 启动防误触安全锁：正在清空桌面图标...")
        self.toggle_desktop_icons(show=False)
        try:
            if not self.bring_pubg_to_front() and not self._launch_or_wait_for_pubg():
                return
            self.mid_game_counter = 0
            watchdog_timer = time.monotonic()
            while self.running:
                if self.is_paused:
                    time.sleep(1)
                    watchdog_timer = time.monotonic()
                    continue
                if self._key_down(win32con.VK_END): break

                if not self.pubg_hwnd or not win32gui.IsWindow(self.pubg_hwnd):
                    for attempt in range(1, 4):
                        print(f'游戏窗口失效，重新查找窗口 ({attempt}/3)...')
                        if not self._wait_while_running(2):
                            return
                        if self.bring_pubg_to_front():
                            watchdog_timer = time.monotonic()
                            break
                    else:
                        print('未能重新连接 PUBG 窗口，停止脚本。未关闭或重启游戏。')
                        return
                    continue

                if time.monotonic() - watchdog_timer > 300:
                    print('主循环 5 分钟未识别到进展，停止脚本。未关闭或重启游戏。')
                    return

                if self.is_waiting_for_jump: time.sleep(1); continue

                game_img, window_info = self.capture_game_screen()
                if game_img is None or window_info is None: time.sleep(2); continue

                if self.handle_endgame(game_img, window_info):
                    self.has_marked_this_match = False
                    self.is_waiting_for_jump = False
                    self.best_jump_point_coords = None
                    self.initial_target_coords = None
                    self._daily_done_this_match = False
                    self._prestart_done = False
                    walker = getattr(self, '_resource_walker', None)
                    if walker is not None:
                        walker.reset()
                    damage = getattr(self, '_damage_runner', None)
                    if damage is not None:
                        damage.reset()
                    continue

                if hasattr(self, 'handle_password_input'):
                    if self.handle_password_input(game_img, window_info): continue

                f_start, c_start, pos_start = self.find_image(game_img, 'start_btn')
                f_load = not f_start and self.find_image(game_img, 'loading')[0]
                f_count4, c_count4 = False, 0.
                if not f_start and not (f_load and self._match_requested):
                    f_count4, c_count4, _ = self.find_image(game_img, 'count4')
                now = time.strftime("%H:%M:%S")

                if not f_start and (f_count4 or (f_load and self._match_requested)):
                    self.damage_gate.begin()

                if f_start:
                    if not self._allow_match():
                        break
                    if not self._lobby_side_tasks(game_img, window_info, now):
                        continue
                    self._match_requested = True
                    print(f"\n[{now}] 🖱️ 检测到【大厅界面】(得分:{c_start:.2f})，开始【双击】匹配")
                    # 🌟 4. 喂狗：看到开始按钮，说明游戏健康，重置看门狗寿命
                    watchdog_timer = time.monotonic()

                    self.has_marked_this_match = False
                    self.is_waiting_for_jump = False
                    self.best_jump_point_coords = None
                    self.initial_target_coords = None
                    self.mid_game_counter = 0

                    win_x, win_y = window_info['screen_pos']
                    bor_x, bor_y = window_info['border']
                    real_w, real_h = window_info['real_client_size']

                    real_click_x = int(pos_start[0] * (real_w / 1920.0))
                    real_click_y = int(pos_start[1] * (real_h / 1080.0))
                    # 双击匹配：第二次落在按钮内略有偏移的位置，间隔随机
                    self._human_react()
                    self._human_click(win_x + bor_x + real_click_x, win_y + bor_y + real_click_y)
                    time.sleep(humanize.lognormal_delay(0.22, 0.35, 0.11, 0.45))
                    self._human_click(win_x + bor_x + real_click_x, win_y + bor_y + real_click_y)
                    time.sleep(humanize.lognormal_delay(5.0, 0.1, 4.3, 5.8))

                elif f_load:
                    print(f"[{now}] ⏳ 画面加载中...", end="\r", flush=True)
                    time.sleep(humanize.lognormal_delay(3.0, 0.12, 2.5, 3.6))

                elif not self.has_marked_this_match:
                    f_naozhong, _, _ = self.find_image(game_img, 'naozhong')
                    if not f_naozhong:
                        print(f"[{now}] 🗺️ 正在试探：按 M 键打开地图... (等待 naozhong.png)    ", end="\r", flush=True)
                        self._human_key_hold('m', humanize.hold_time(0.07, 0.11, 0.2))
                        time.sleep(humanize.lognormal_delay(1.5, 0.2, 1.1, 2.0))
                        continue

                    mx, my = window_info['map_offset']
                    map_img = game_img[my:my + self.MAP_SIZE, mx:mx + self.MAP_SIZE]
                    flight_path = self.extract_flight_path_v2(map_img)

                    is_real_flight_path = False
                    if flight_path and len(flight_path) > 50:
                        xs, ys = [p[0] for p in flight_path], [p[1] for p in flight_path]
                        if (max(xs) - min(xs)) > 400 or (max(ys) - min(ys)) > 400: is_real_flight_path = True

                    if not is_real_flight_path and not f_count4:
                        self.mid_game_counter += 1
                        print(f"[{now}] ⏳ 未提取到航线与倒计时，防误判确认中 ({self.mid_game_counter}/4)...", end="\r",
                              flush=True)
                        if self.mid_game_counter >= 4:
                            print(f"\n\n[{now}] ⚠️ 连续多次确认无果，判定游戏已在【中途阶段】！放弃识别返回大厅...")
                            self._human_key_hold('m', humanize.hold_time(0.07, 0.11, 0.2))
                            time.sleep(humanize.lognormal_delay(5.0, 0.1, 4.3, 5.8))
                            self.mid_game_counter = 0
                        else:
                            time.sleep(humanize.lognormal_delay(2.0, 0.15, 1.6, 2.5))
                        continue
                    else:
                        self.mid_game_counter = 0

                    if is_real_flight_path:
                        self.damage_gate.begin()
                        print(f"\n[{now}] ✅ 识别到闹钟并成功提取到真实航线！确认已准备就绪！")
                        if self.smart_mark(flight_path, window_info) and self.running:
                            self.has_marked_this_match = True
                            print("\n🛬 跳伞落地完毕，主引擎正式启动地面突击！")
                            self.start_auto_run(window_info)

                        # 跳伞和地面阶段同步运行；中断返回也不应被算作主循环卡死。
                        watchdog_timer = time.monotonic()
                    else:
                        print(f"[{now}] ⏳ 倒计时识别中 (得分:{c_count4:.2f})，航线加载中，关闭地图等待刷新...")
                        self._human_key_hold('m', humanize.hold_time(0.07, 0.11, 0.2))
                        time.sleep(humanize.lognormal_delay(3.0, 0.15, 2.4, 3.8))

        except KeyboardInterrupt:
            pass
        finally:
            print("\n\n🛑 接收到退出指令，安全释放按键。")
            self.request_stop()
            # 🛡️ 新增：解除安全锁，恢复桌面！
            print("🛡️ 释放安全锁：正在恢复桌面图标...")
            self.toggle_desktop_icons(show=True)

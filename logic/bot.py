import time
from functools import cached_property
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
from core import humanize
from core.aim import HumanAim
from core.flight import LandingDetector
from core.combat_hud import combat_state
from core.display import map_view, match_hud_template, screen_point
from core.buildings import FacadeWorker, facade, indoors
from core.ground import (DamageDodge, DoorEntry, DoorPrompt, DoorTrack, LocalRoute, OpenEntrance,
                         RoomProbe, ShelterExit, door_candidate, ground_level_doors, marked_entrance,
                         open_landing_lane, room_view, stair_center)
from core.landing_map import HouseRoute, LandingMap, dim_compass_pin, near_roof_pin
from core.map_vision import player_position
from core.damage import DamageGate, read_settlement
from core.observer import MODELS, Observer, load_person_model, person_rows
from core.daily_supply import DailySupplyGate, DailySupplyRunner
from core.circle_runner import CircleRunner
from core.resource_walker import ResourceWalker
from core.damage_mode import CLASS_BODY, DamageRunner, OnnxHeadBodyDetector
from core.prestart import PreStartSetup
from core.training import TrainingVision
from core.training_map import TrainingMap, TrainingMapVision, scene_pin_x
from core.training_radar import training_radar_distance, training_radar_offset
from core.lobby import LobbyModeVision, LobbyTabs, MODE_LABELS, read_map_name, ready_status
from core.activity import ActivityPopup
from core.party import PartyVision
from core.strategy import StrategySettings
from logic.solo import ROOM_STAY_SECONDS, RoomInventory, SoloPlay, cursor_visible, pickup_nearby
from core.mixins import WindowMixin, VisionMixin, MathMixin, ActionMixin


class PUBGSmartMarkerV9(WindowMixin, VisionMixin, MathMixin, ActionMixin):
    match_log = None  # 控制台为 F8 / F10 任务提供，每次启动独立。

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
        self.secondary_password = ''
        self.password_attempted = False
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
        self.yolo_overlay_enabled = False
        self.yolo_overlay_sink = None
        self.observer = None
        self._solo_model = None
        self.observe_error = ''
        self._monitor_focus = False
        self._pause_generation = 0
        # 细节设置（模式/补给/补点/队伍选择/进圈等）由控制台在启动前写入
        self.strategy = StrategySettings()
        self._daily_gate = DailySupplyGate()
        self._daily_runner = DailySupplyRunner(self)
        self._prestart = PreStartSetup(self)
        # 训练入口视觉状态机：只在确认“训练”标签/卡片后点击，不复用普通模式开始按钮。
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
        self.password_template = self._load_img("pin_title.png")
        self.err_template = self._load_img("err.png")
        self.back_template = self._load_img("back.png")
        self.next_template = self._load_img("next.png")
        self.confirm_template = self._load_img("confirm.png")
        self.close_template = self._load_img("close.png")
        self.cancel_template = self._load_img("cancle.png")
        self.flying_ui_template = self._load_img("flying_ui.png")
        self.speed_ui_template = self._load_img("flying_ui2.png")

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
        print("💡 快捷键已启动：【F8】启动靶场，【F10】启动挂机，【HOME】暂停/继续")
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

    def _detections(self, frame, *, conf=0.5, classes=(0, 1)):
        # 叠加调试可以放宽置信度并查看全部类别；游戏动作仍使用默认门限和类别。
        results = self.yolo_model.predict(source=frame, conf=conf,
                                          classes=None if classes is None else list(classes),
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

    def get_radar_distance(self, game_img, *, training=False, landing=False):
        if training:
            return training_radar_distance(game_img, self.radar_templates)
        offset = self._radar_offset(game_img, landing=landing)
        return math.hypot(*offset) if offset is not None else None

    def _radar_offset(self, game_img, *, landing=False, roof=False):
        """地面近标以玩家圆点校正；绕楼用图钉尖端而非悬在屋顶上方的图标中心。"""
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
            # 掩膜模板在纯色区域可能产生 inf/NaN，不能让它覆盖真正的图钉。
            res[~np.isfinite(res)] = -1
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
            if (landing or roof) and dist <= 65:
                player = player_position(minimap)
                if player is not None and math.dist(player, (user_x, user_y)) <= 20:
                    user_x, user_y = player
                elif roof:
                    return None  # 不以偏移的搜索框中心累计绕行角度
            if roof:
                if dist > 65:
                    return None
                target_y = best_loc[1] + th - 1
            return target_x - user_x, target_y - user_y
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
                    if pydirectinput.keyUp(key, _pause=False) is False:
                        raise RuntimeError('系统未确认松键')
                    self._ground_keys[key] = False
                except Exception as exc:
                    print(f'松开 {key} 失败：{exc}')

    def _ensure_keys_released(self):
        """在输入锁内调用。失败时保留未松开的键，供停止流程重试。"""
        self._release_ground_keys()
        if self._ground_keys and any(self._ground_keys.values()):
            self.running = False
            raise RuntimeError('仍有移动键未释放，已停止任务，请检查键盘后重试')

    def ensure_keys_released(self):
        """启动前释放上次任务仍按住的键；未能全部释放时抛出 RuntimeError。"""
        with self._input_lock:
            self._ensure_keys_released()

    def _cancel_observer(self):
        observer = getattr(self, 'observer', None)
        if observer is not None:
            observer.cancel()

    def _close_observer(self):
        observer = getattr(self, 'observer', None)
        self.observer = None
        if observer is not None:
            observer.close()

    def _show_detections(self, scene, people, info):
        sink = getattr(self, 'yolo_overlay_sink', None)
        if sink is not None:
            # -1 仅为叠加层标签，绝不混入建筑/门识别或人物决策。
            sink([*scene, *((*box, -1) for box in people)], info)

    def _observe_frame(self, frame, *, training=False):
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
                    if training:
                        self.observer.training = True
                        self.observer.training_detector = self.training_detector
                    if solo and not training:
                        self.observer.model = getattr(self, '_solo_model', None)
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

    def _game_in_foreground(self):
        hwnd = self.pubg_hwnd
        return bool(hwnd and win32gui.GetForegroundWindow() == hwnd and not win32gui.IsIconic(hwnd))

    def _pause_locked(self):
        self.pause_hint = ''
        self.is_paused = True
        self._pause_generation = getattr(self, '_pause_generation', 0) + 1
        self._cancel_observer()
        self._release_ground_keys()

    def toggle_pause(self):
        with self._input_lock:
            if not self.running:
                return
            if self.is_paused and self.pubg_hwnd and not self._game_in_foreground():
                print('请先切回 PUBG，再按 HOME 恢复。')
                return
            if self.is_paused:
                self.is_paused = False
            else:
                self._pause_locked()
                if self._ground_keys and any(self._ground_keys.values()):
                    self.request_stop()
                    print('暂停时松键失败，已停止任务，请检查键盘状态。')
                    return
            print('⏸️ 脚本已暂停' if self.is_paused else '▶️ 脚本继续运行')

    def _ground_input_allowed(self):
        """输入只允许发给前台 PUBG；失焦时暂停而不是销毁当前任务。"""
        with self._input_lock:
            if not self.running or self.is_paused:
                return False
            if not self._game_in_foreground():
                self._pause_locked()
                print('游戏窗口失去焦点，已暂停当前任务；切回 PUBG 后按 HOME 恢复。')
                return False
            return True

    def _wait_for_game_input(self):
        """仅供工作线程在阶段边界调用。输入回调只取消，不持锁等待。"""
        while not self._ground_input_allowed():
            if not self.is_paused or not self._wait_while_running(0):
                return False
        return True

    def _set_ground_key(self, key, state):
        with self._input_lock:
            if self._ground_keys is None or self._ground_keys[key] == state:
                return
            if state and not self._ground_input_allowed():
                return
            action = pydirectinput.keyDown if state else pydirectinput.keyUp
            if action(key) is False:
                self.request_stop()
                raise RuntimeError(f'按键状态变更失败：{key}')
            self._ground_keys[key] = state

    def _plain_map_input_allowed(self):
        # VK_MENU 包括左右 Alt。只检查当前按下状态，不替用户释放按键。
        if self._key_down(win32con.VK_MENU):
            print('地图：检测到 Alt 按下，已取消本次操作，避免添加或删除路线标记。请松开 Alt。')
            return False
        return True

    def _map_right_click(self, x=None, y=None):
        """已复核的地图坐标原地点击；跑圈和补点先移动，再检查修饰键。"""
        if (x is None) != (y is None):
            return False
        if x is not None:
            if not self._ground_input_allowed() or self.human_move_cursor(*humanize.jitter_point(x, y)) is False:
                return False
        with self._input_lock:
            if not self._ground_input_allowed() or not self._plain_map_input_allowed():
                return False
            return self.human_click(move=False, button='right') is not False

    def _ground_press(self, key):
        if not self._ground_input_allowed() or (key == 'delete' and not self._plain_map_input_allowed()):
            return False
        self.human_key_tap(key)
        return True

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
        # 切窗时丢弃本帧坐标，不能在恢复后补点旧位置。
        if not self._ground_input_allowed():
            return False
        x, y = humanize.jitter_point(x, y)
        return self.human_click(x, y, **kwargs)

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
        return not self.running

    def handle_secondary_password(self, game_img, window_info):
        # 旧调用入口共用同一套空配置和失焦保护。
        return self.handle_password_input(game_img, window_info)

    _ENDGAME_BUTTONS = ('err', 'confirm', 'close', 'next', 'back', 'cancel')

    _RESULT_BUTTONS = ('back', 'next', 'close', 'confirm')

    def _result_visible(self, frame, button=None):
        if frame is None:
            return False
        bottom = frame[int(frame.shape[0] * .4):]
        names = (button,) if button else self._RESULT_BUTTONS
        return any(self.find_image(bottom, name)[0] for name in names)

    def _check_settlement(self, frame, button=None):
        """同一结算按钮仍可见时取第二帧，伤害和 BP 分别校验。"""
        unknown = (None, None)
        if not self._ground_input_allowed():
            return unknown
        first = read_settlement(frame)
        if first == unknown or not self._ground_input_allowed():
            return unknown
        other, _ = self.capture_game_screen()
        if not self._result_visible(other, button) or not self._ground_input_allowed():
            return unknown
        second = read_settlement(other)
        if not self._ground_input_allowed():
            return unknown
        return tuple(a if a == b else None for a, b in zip(first, second))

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
                        value, bp = self._check_settlement(game_img, btn_name)
                        self.damage_gate.observe(value, bp=bp)
                        if value is not None:
                            print(f'结算页个人伤害：{value}')
                        if not self._ground_input_allowed():
                            return True
                        # OCR 期间可能换页，不能继续点击旧按钮。
                        fresh, window_info = self.capture_game_screen()
                        if window_info is None or not self._result_visible(fresh, btn_name):
                            return True
                print(f"\n   💀 发现脱战按钮 [{btn_name}.png]！执行脱战！")
                click_x = 1920 * 0.08 if btn_name == 'back' else pos[0]
                button = screen_point(window_info, click_x, pos[1] + int(h * 0.4))
                self._human_react()
                self._human_click(*button)
                # 结算可能有多页，逐页识别；不要让第二次点击跳过伤害页。
                if not tracking or btn_name not in self._RESULT_BUTTONS:
                    time.sleep(humanize.lognormal_delay(0.5, 0.25, 0.3, 0.85))
                    self._human_click(*button)
                time.sleep(humanize.lognormal_delay(1.5, 0.2, 1.1, 2.0))
                return True
        return False

    def smart_mark(self, flight_path, window_info):
        print("\n" + "=" * 60)
        print("🗺️  计算航线与区域初标...")
        print("=" * 60)
        best_target, best_coords, min_dist = self.find_best_target(flight_path)
        if best_target is None:
            return False
        screen_x, screen_y = self.convert_to_screen(best_coords, window_info)
        if screen_x is not None and screen_y is not None:
            time.sleep(humanize.react_time(0.1, 0.16, 0.26))
            if min_dist > 100.0:
                print(f"\n⛔ 警告: 目标点 {best_target['name']} 理论最短距离为 {min_dist:.1f}px")
                print("⛔ 距离超过战术底线 (100px)！航线过偏，准备主动秒退本局...")
                self._human_key_hold('m', humanize.hold_time(0.08, 0.12, 0.2))
                time.sleep(humanize.lognormal_delay(1.0, 0.2, 0.75, 1.35))
                self._human_key('esc')
                time.sleep(humanize.lognormal_delay(1.0, 0.2, 0.75, 1.35))
                if not self._wait_for_game_input():
                    return False
                game_img, new_window_info = self.capture_game_screen()
                if not self._ground_input_allowed():
                    return False
                found, _, pos = self.find_image(game_img, 'leave_game')
                if not found or new_window_info is None:
                    print('未确认离开按钮，停止脚本，不再按固定位置盲点。')
                    self.request_stop()
                    return False
                self._human_react()
                self._human_click(*screen_point(new_window_info, *pos))
                time.sleep(humanize.lognormal_delay(1.0, 0.2, 0.75, 1.35))
                self.is_waiting_for_jump = False
                self.has_marked_this_match = False
                return False

            for attempt in range(3):
                if attempt and not self._wait_while_running(.5):
                    return False
                if LandingMap(self).mark_jump(window_info, best_coords):
                    break
            else:
                print('航线：连续三次未确认区域初标，停止任务，不启用跳伞导航。')
                self.request_stop()
                return False
            print(f"   🎯 已确认跳伞区域初标: {best_target['name']}")
            self.initial_target_coords = best_coords
            self.current_target_id = best_target['id']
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
            self._human_click(*screen_point(current_win_info, 960, 540))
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
            if not self._ground_input_allowed():
                continue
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
                continue  # 按键前的截图不是地图，下一轮重新截图再定位。

            found_count4, _, _ = self.find_image(game_img, 'count4')
            if found_count4:
                jump_timeout_start = None
                has_boarded_plane = False
                last_user_pos = None
                time.sleep(humanize.lognormal_delay(0.5, 0.25, 0.32, 0.8))
                continue

            mx, my = new_window_info['map_offset']
            map_img = map_view(game_img, new_window_info)[my:my + self.MAP_SIZE, mx:mx + self.MAP_SIZE]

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
            if not self._ground_input_allowed():
                paused_at = time.time()
                if not self._wait_for_game_input():
                    return False
                align_start += time.time() - paused_at
                aligned = 0
                continue
            c_img, latest_info = self.capture_game_screen()
            if c_img is None:
                time.sleep(humanize.lognormal_delay(0.03, 0.3, 0.015, 0.06))
                continue
            if latest_info:
                window_info = latest_info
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
        self._human_click(*screen_point(window_info, 960, 540))

        # 算出从开始校准到现在花了多少时间
        time_spent = time.time() - align_start
        if time_spent < 0.5:
            print(f"   ⏳ 校准太快(仅{time_spent:.1f}s)，等待出舱动画结束...")
            time.sleep(0.5 - time_spent)
        time.sleep(humanize.lognormal_delay(0.5, 0.25, 0.32, 0.8))
        # 飞行与地面不会同时执行，共用同一份持键记录，暂停或停止时均可释放。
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
        if not self._wait_for_game_input():
            return False
        print('落地交接：已释放飞行按键，准备抬起视角。')
        try:
            moved = self.rotate_mouse_raw(0, int(-1680 * random.uniform(0.95, 1.05)),
                                          duration=random.uniform(0.42, 0.56))
        except (win32api.error, OSError) as exc:
            return self._pause_landing_view(f'调整视角失败（{type(exc).__name__}）：{exc}')
        if moved is False:
            return self._pause_landing_view('调整视角被中断')
        if not self._wait_while_running(humanize.lognormal_delay(0.5, 0.25, 0.32, 0.8)):
            return False
        if not self._wait_for_game_input():
            return False
        print('落地交接：准备切换人称。')
        self._human_key('v')
        return self.running

    def _pause_landing_view(self, reason):
        # 已确认落地、飞行按键已释放。镜头可能已移动一部分，恢复时不重放移动或 V。
        with self._input_lock:
            if not self.running:
                return False
            if not self.is_paused:
                self._pause_locked()
            self.pause_hint = '请手动调好游戏视角和人称，按 HOME 继续地面导航。'
            print(f'落地交接：{reason}，已暂停。{self.pause_hint}')
        return self._wait_for_game_input()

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
            if d_img is None:
                self._release_ground_keys()
                time.sleep(.1)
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

        landing = LandingDetector(self.flying_ui_template, self.speed_ui_template)

        def confirmed(frame, stage):
            landed = landing.update(frame)
            if landing.scores is not None:
                altitude, speed = landing.scores
                print(f'{stage} | 海拔 {altitude:.2f} | KM/H {speed:.2f}（阈值 {landing.THRESHOLD:.2f}）'
                      f' | 落地确认 {landing.streak}/{landing.REQUIRED_FRAMES}', end='\r', flush=True)
            return landed

        print("   🪂 进入俯冲阶段，8 秒后开始检测落地...")
        while time.time() - dive_start < 30:
            if self.is_paused:
                landing.interrupt()
                time.sleep(0.1)
                dive_start += 0.1
                continue
            if self.check_interrupt() or not self._ground_input_allowed():
                if self.is_paused and self.running:
                    landing.interrupt()
                    continue
                return False
            self._set_ground_key('w', True)
            self._set_ground_key('shift', True)
            d_img, current_window_info = self.capture_game_screen()
            if not self.running:
                return False
            if self.is_paused:
                landing.interrupt()
                continue
            if d_img is None:
                landing.interrupt()
                self._release_ground_keys()
                time.sleep(humanize.lognormal_delay(0.05, 0.3, 0.025, 0.085))
                continue

            if self.handle_endgame(d_img, current_window_info, moving=True):
                return False

            dive_time = time.time() - dive_start
            if dive_time > 8.0 and confirmed(d_img, f'俯冲 {dive_time:.1f}s'):
                print(f'\n俯冲 {dive_time:.1f}s，已连续确认落地。')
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

        # 临近超时时可能只有一两帧触地画面。先松键，再用新帧复核，不继续俯冲。
        with self._input_lock:
            self._ensure_keys_released()
        print('\n俯冲达到时限，已松开飞行按键，正在复核落地。')
        landing.interrupt()
        for _ in range(6):
            if not self._wait_while_running(.1) or self.check_interrupt() or not self._wait_for_game_input():
                return False
            frame, info = self.capture_game_screen()
            if not self.running:
                return False
            if self.is_paused or frame is None:
                landing.interrupt()
                continue
            if self.handle_endgame(frame, info, moving=True):
                return False
            if confirmed(frame, '落地复核'):
                print('\n复核已确认落地。')
                return True
        print('未能在时限内确认落地，跳过地面任务。')
        return False

    def check_landing_bag(self):
        with self._input_lock:
            if not self._landing_pending:
                return
            scan = pydirectinput.KEYBOARD_MAPPING.get('tab')
            vk = ctypes.windll.user32.MapVirtualKeyW(scan, 1) if scan else 0
            if not vk or self._key_down(vk):
                self._landing_pending = False
                return
            scan = pydirectinput.KEYBOARD_MAPPING.get('m')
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

    @cached_property
    def training_vision(self):
        return TrainingVision(self._load_img)

    @cached_property
    def mode_vision(self):
        return LobbyModeVision(self._load_img)

    @cached_property
    def party_vision(self):
        return PartyVision(self._load_img)

    @cached_property
    def activity_popup(self):
        return ActivityPopup(self._load_img)

    def close_activity_popup(self, frame, info):
        """返回 True 表示该帧属于活动中心，调用方必须丢弃旧帧、重新识别。"""
        if not self.activity_popup.visible(frame, info):
            return False
        for attempt in (1, 2):
            # 每次按键前用新截图复核，避免用户已关闭弹窗时打开系统菜单。
            if not self._wait_while_running(.2) or not self._ground_input_allowed():
                return True
            fresh, current = self.capture_game_screen()
            if current != info or not self.activity_popup.visible(fresh, current):
                return True
            with self._input_lock:
                if not self._ground_input_allowed():
                    return True
                print(f'启动弹窗：已确认「活动中心」和「ESC 关闭」，按 ESC 关闭（{attempt}/2）。')
                self.human_key_tap('esc')
            if not self._wait_while_running(1.2) or not self._ground_input_allowed():
                return True
            fresh, current = self.capture_game_screen()
            if current != info or not self.activity_popup.visible(fresh, current):
                return True
        print('活动中心仍未关闭，已停止任务。请手动关闭后重试。')
        self.request_stop()
        return True

    def training_ready(self, frame=None, info=None):
        """进场需确认训练岛 HUD 或站姿图标，并排除大厅、加载和登录。"""
        if not self._ground_input_allowed() or cursor_visible():
            return False
        if frame is None:
            frame, info = self.capture_game_screen()
        if frame is None or info is None or not self.training_vision.standing(frame, info):
            return False
        if any(self.find_image(frame, name)[0] or (name == 'loading' and self.loading_visible(frame, info)) for name in ('start_btn', 'loading', 'password')):
            return False
        return self._ground_input_allowed() and not cursor_visible()

    def _click_verified_action(self, action, info, resolve, *, button="left", direct=False):
        """移动鼠标后、点击前复核目标，避免把旧坐标点到别的页面。"""
        if not self._ground_input_allowed() or not action or info is None:
            return False
        point = screen_point(info, *action[1])
        if direct:
            # 地图标点和刷新器只定位、复核、单击，不拖拽。
            win32api.SetCursorPos(point)
            if not self._wait_while_running(.12) or not self._ground_input_allowed():
                return False
        else:
            path = humanize.cursor_path(*win32gui.GetCursorPos(), *point)
            if not humanize.play_cursor_path(path, lambda x, y: win32api.SetCursorPos((x, y)),
                                             cancelled=lambda: not self._ground_input_allowed()):
                return False
        frame, current = self.capture_game_screen()
        if frame is None or current != info:
            if button == 'right':
                print('地图标点：复核截图失败或窗口位置已变化。')
            return False
        fresh = resolve(frame, current)
        if not fresh or fresh[0] != action[0] or math.dist(fresh[1], action[1]) > 5:
            return False
        with self._input_lock:
            if not self._ground_input_allowed():
                return False
            offset = math.dist(win32gui.GetCursorPos(), point)
            if offset > 5:
                if button == 'right':
                    print(f'地图标点：光标偏离目标 {offset:.1f} 像素，取消点击。')
                return False
            if button == 'right':
                return self._map_right_click()
            return self.human_click(move=False) is not False

    def _click_training(self, action, info):
        return self._click_verified_action(action, info, self.training_vision.lobby_action)

    def _click_training_item(self, action, info):
        def resolve(frame, current):
            return self.training_vision.item_action(frame, current, require_hover=action[0] == 'm416')

        return self._click_verified_action(action, info, resolve, direct=True)

    def _switch_lobby_mode(self, tabs, info, target):
        # 落键前仍应是原模式，且目标标签不能移位；切换结果由主循环用下一帧确认。
        def resolve(frame, current):
            fresh = self.mode_vision.detect(frame, current)
            if (fresh and fresh.selected == tabs.selected and ready_status(frame)[0] != 'waiting'
                    and self.party_vision.lobby_status(frame, current) == 'solo'):
                return fresh.switch_to(target)
            return None

        return self._click_verified_action(tabs.switch_to(target), info, resolve)

    def enter_training(self):
        """支持从大厅进入，或以连续两帧训练岛专属证据恢复现场。"""
        self._monitor_focus = True
        self._training_new_match = False
        print('靶场：等待大厅「训练」标签或训练岛画面，请保持 PUBG 在前台。')
        starts = switches = 0
        previous_island = None
        retry_at = 0.
        remaining = 300
        while remaining > 0 and self._wait_while_running(0):
            remaining -= 1
            if not self._wait_for_game_input():
                return False
            frame, info = self.capture_game_screen()
            previous, previous_island = previous_island, None
            if frame is not None and info is not None and self.handle_password_input(frame, info):
                continue
            if (frame is not None and info is not None and not self.close_activity_popup(frame, info)
                    and not self.loading_visible(frame, info) and not self.find_image(frame, 'loading')[0]):
                if starts and (self.training_vision.item_open(frame, info) or self.training_ready(frame, info)):
                    self._training_new_match = True
                    return self._equip_training(frame, info)
                if not starts or time.monotonic() >= retry_at:
                    action = self.training_vision.lobby_action(frame, info)
                    if not starts and not action:
                        if self.training_vision.island_hud(frame, info) and self.training_ready(frame, info):
                            previous_island = ('地面', info)
                        elif self.training_map_vision.locate(frame, info) is not None:
                            previous_island = ('地图', info)
                        if previous_island and previous_island == previous:
                            print(f'靶场：已确认训练岛{previous_island[0]}，直接进入标点流程。')
                            return True
                    if action and action[0] == 'start':
                        if starts >= 4:
                            print('靶场：连续 4 次匹配未进入，已停止。')
                            return False
                        if self._click_training(action, info):
                            starts += 1
                            retry_at = time.monotonic() + 3.
                            remaining = 360
                            print(f'靶场：已确认训练卡片，点击「开始」({starts}/4)，等待进场。')
                    elif action and not starts and switches < 3 and self._click_training(action, info):
                        switches += 1
                        print(f'靶场：已点击顶部「训练」({switches}/3)，等待训练卡片。')
                        if not self._wait_while_running(1):
                            return False
            if not self._wait_while_running(.5):
                return False
        if self.running:
            print('靶场：未确认进入训练场，请检查大厅、匹配或加载状态。')
        return False

    def _equip_training(self, frame, info):
        """只在本次训练匹配后调用。点击是请求，计数变化或武器栏才是回执。"""
        vision = self.training_vision
        expanded = equipped = False
        ready = opens = attempts = closes = clicks = pending = 0
        before = None
        for _ in range(48):
            if not self._ground_input_allowed():
                if not self._wait_for_game_input():
                    return False
                frame, info = self.capture_game_screen()
                ready = 0
            delay = .35
            if (frame is None or info is None or self.loading_visible(frame, info)
                    or self.find_image(frame, 'loading')[0]):
                ready = 0
            elif vision.item_open(frame, info):
                ready = 0
                count = vision.item_count(frame, info)
                if clicks and not equipped:
                    if before == 0 and count == 1:
                        print('靶场：M416 点击后物品数从 0/200 变为 1/200。')
                        equipped = True
                    elif count != 0 and vision.rifle_visible(frame, info):
                        print('靶场：已识别到右下武器栏的步枪图标。')
                        equipped = True
                if equipped:
                    if closes >= 2:
                        print('靶场：刷新器未关闭，停止任务。')
                        return False
                    print(f'靶场：按 Esc 关闭物品刷新器（{closes + 1}/2），等待地面画面。')
                    self._ground_press('esc')
                    closes += 1
                    delay = .8
                elif pending:
                    # 留出游戏更新计数的时间，不在连续帧重复点击。
                    pending -= 1
                elif clicks >= 3:
                    print('靶场：3 次点击后仍未确认获得步枪，保留刷新器，不开图。')
                    return False
                else:
                    item = vision.item_action(frame, info)
                    # 已展开过列表，短暂丢失 M416 时也不能再点标题收起。
                    if item and (item[0] == 'm416' or not expanded):
                        if attempts >= 8:
                            print('靶场：未能复核按钮位置或 M416 白底悬停状态，停止选枪。')
                            return False
                        attempts += 1
                        rifle = item[0] == 'm416'
                        if rifle:
                            expanded = True
                        if self._click_training_item(item, info):
                            expanded = True
                            if rifle:
                                before = count
                                clicks += 1
                                pending = 3
                                print(f'靶场：已请求 M416（{clicks}/3），等待物品数变化或武器栏图标。')
                            else:
                                print('靶场：已单击突击步枪，等待列表展开。')
                            delay = .55
            elif self.training_ready(frame, info):
                ready += 1
                if ready >= 2:
                    if equipped or (clicks and vision.rifle_visible(frame, info)):
                        print('靶场：已返回地面，继续训练点位流程。')
                        return True
                    if opens >= 2 or clicks >= 3:
                        print('靶场：未确认获得武器，停止选枪，请检查刷新器和逗号键。')
                        return False
                    print('靶场：未确认获得步枪，按逗号重新唤起物品刷新器。')
                    self._ground_press(',')
                    opens += 1
                    ready = pending = 0
                    expanded = False
                    delay = 1.2
            else:
                ready = 0
            if not self._wait_while_running(delay) or not self._wait_for_game_input():
                return False
            frame, info = self.capture_game_screen()
        if equipped:
            print('靶场：已确认物品，但未返回地面。' +
                  ('仍检测到鼠标光标，请关闭菜单。' if cursor_visible() else '未识别到训练岛 HUD 或站姿图标。'))
        else:
            print('靶场：未确认选枪结果，停止任务。')
        return False

    @cached_property
    def training_detector(self):
        return OnnxHeadBodyDetector(MODELS / 'v26.onnx')

    def prepare_training_view(self):
        """仅在 F8 首次关图后执行；重新标房、暂停恢复都不再次切换。"""
        fresh = getattr(self, '_training_new_match', False)
        self._training_new_match = False
        generation = getattr(self, '_pause_generation', 0)
        for attempt in range(1 if fresh else 2):
            if attempt and not self._wait_while_running(.12):
                return False
            if not self._ground_input_allowed() or self.check_interrupt():
                return False
            frame, info = self.capture_game_screen()
            if frame is None or not self.training_ready(frame, info):
                print('靶场：尚未确认返回地面，未发送视角键。')
                return False
            if fresh:
                break
            # 站姿图标不能区分人称。接管已在岛上的角色时只认连续贴底的自身大框。
            try:
                bodies = self.training_detector.detect(frame)
            except Exception as exc:
                print(f'靶场：无法核验现有视角（{type(exc).__name__}），保留当前视角。')
                return True
            h, w = frame.shape[:2]
            if not any(d.cls == CLASS_BODY and d.conf >= .68 and .22*w <= d.center[0] <= .53*w
                       and d.y2 >= .965*h and d.height >= .32*h and d.width >= .095*w for d in bodies):
                print('靶场：接管时未连续看到第三人称自身，保留当前视角，避免反向切换。')
                return True
        with self._input_lock:
            if (not self._ground_input_allowed() or self.check_interrupt() or cursor_visible()
                    or generation != getattr(self, '_pause_generation', 0)):
                return False
            if False in self.human_key_tap('v'):
                print('靶场：视角键发送失败，停止测试。')
                return False
        print('靶场：已按 V 请求切换第一人称。')
        return self._wait_while_running(.4) and self._wait_for_game_input()

    @cached_property
    def training_map_vision(self):
        return TrainingMapVision(self._load_img)

    def prepare_training_map(self, route=None):
        """F8 进场和重选均验证专用地图，确认回到地面后才允许移动。"""
        area = self.strategy.training_area
        if route is None:
            self._training_route = route = None if area == '不自动标点' else HouseRoute(
                coarse=True, recovery_delays=(15, 30, 60))
        if area == '不自动标点':
            print('训练岛：按设置跳过开图标点。')
            return True
        vision = self.training_map_vision
        if vision.features is None:
            print('训练岛：无法核验专用地图，已停止。')
            return False
        if not self._wait_for_game_input() or self.check_interrupt():
            return False
        # Esc 后短暂黑帧或 HUD 闪烁不应直接结束 F8。已开图则不要再按 M。
        def sample():
            frame, info = self.capture_game_screen()
            return frame, info, vision.locate(frame, info)

        def wait_frame():
            return self._wait_while_running(.25) and self._wait_for_game_input() and not self.check_interrupt()

        for attempt in range(8):
            if attempt and not wait_frame():
                return False
            frame, info, view = sample()
            if view is not None or (frame is not None and self.training_ready(frame, info)):
                break
        else:
            print('训练岛：等待地面画面超时，未按地图键。')
            return False

        for attempt in (1, 2):
            if view is not None:
                break
            print(f'训练岛：打开专用地图，目标为「{area}」（{attempt}/2）。')
            self._ground_press('m')
            stable = 0
            for tick in range(12):
                if not wait_frame():
                    return False
                frame, info, view = sample()
                if view is not None:
                    break
                # 只有最后两帧仍确认在地面时才补按；加载中、菜单或其他地图不按。
                if tick >= 10:
                    stable = stable + 1 if frame is not None and self.training_ready(frame, info) else 0
            if stable < 2:
                break
        if view is None:
            print('训练岛：未识别到专用地图，已停止。请检查地图键、地图缩放及界面遮挡。')
            return False

        try:
            target = TrainingMap(self).remark(info, area, route)
        except (cv2.error, win32api.error, OSError) as exc:
            print(f'训练岛：地图识别或输入失败，不追旧点：{exc}')
            target = None
        # 可能已经手动关图或弹出菜单，不能无条件再按一次 M。
        if not self._wait_for_game_input() or self.check_interrupt():
            return False
        fresh, current = self.capture_game_screen()
        if vision.locate(fresh, current) is not None:
            self._ground_press('m')
        for _ in range(12):
            if not self._wait_while_running(.25) or not self._wait_for_game_input() or self.check_interrupt():
                return False
            if self.training_ready():
                route.marked(target, time.monotonic())
                print('训练岛：已关图，等待罗盘黄点。' if target else '训练岛：已关图，未确认标点，停步等待。')
                return True
        print('训练岛：未确认返回地面，停止任务，不继续跑动。')
        return False

    def start_auto_run(self, window_info=None, *, training=False):
        import pydirectinput
        pydirectinput.FAILSAFE = False

        print("\n" + "=" * 60)
        print('靶场：地面测试' if training else '全自动：地面导航')
        print("=" * 60)

        # 动态加载交互 UI 资源
        f_tmpl = self._load_img('F.png')
        self._next_full_f = 0.0

        doors = DoorPrompt(f_tmpl, self._load_img('door.png'), self._load_img('door2.png'))
        confirming_push = False
        door_generation = getattr(self, '_pause_generation', 0)
        recently_opened = 0.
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

        def move_ground(*desired):
            # 切换方向先松开不再使用的键，尤其不能按着 S 翻越或横移着对门。
            nonlocal is_sprinting
            for key in ('shift', 'ctrl', 'w', 's', 'a', 'd'):
                if key not in desired:
                    set_key(key, False)
            for key in desired:
                if key:
                    set_key(key, True)
            is_sprinting = False

        def recover(frame, now, moving, *, stuck=False, allow_vault=True):
            """脱困中也每帧复查方向及交互；返回 True 时本帧不再执行正常导航。"""
            action = route.update(frame, now, moving or bool(route.until), stuck=stuck, allow_vault=allow_vault)
            if action is None:
                return False
            walls.invalidate()
            if action == 'blocked':
                stop_all()
                print('跑图：后退并尝试脱困后仍受阻，已暂停，请调整方向后按 HOME。')
                if self.running and not self.is_paused:
                    self.toggle_pause()
                return True
            if houses is not None and houses.active and action in ('vault', 'resume'):
                houses.restart_progress(now)
            # 先松开反向键。恢复时由本帧导航重新决定方向和是否疾跑，不盲目按 Shift+W。
            key = {'back': 's', 'vault': 'w', 'resume': None}.get(action, action)
            if action == 'resume':
                move_ground()
                print('跑图：脱困动作结束，重新跟随原目标。')
                return False
            if not keys_pressed[key]:
                print('跑图：' + {'s': '前方受阻，先后退观察左右通路。', 'a': '向左绕行。',
                                 'd': '向右绕行。', 'w': '尝试向前翻越低障碍。'}[key])
            move_ground(key)
            if action == 'vault' and keys_pressed['w'] and not self.check_interrupt():
                self._ground_press('space')
            time.sleep(.035)
            return True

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

        room = None
        probe = None
        entry_view = None
        exit_retry_at = 0.
        walls = FacadeWorker(facade)
        checked_wall = False
        door_track = DoorTrack()
        last_search = None
        last_building = last_lane = None
        last_offset = last_wall_offset = 0.
        leaving = None
        clear_door_until = 0.
        recheck_entry_at = 0.
        next_item_check = 0.

        # 罗盘黄点记忆变量
        last_valid_tx_time = time.time()

        # F8 使用训练岛首标；正式局沿用已验证的跳伞标，不在落地瞬间删除。
        jump = getattr(self, 'initial_target_coords', None)
        single = getattr(self, 'solo_enabled', False)
        formal_solo = single and not training
        houses = getattr(self, '_training_route', None) if training else None
        if not training and jump is not None:
            houses = HouseRoute.from_jump(jump, time.monotonic(), solo=single)
        # 靶场没有自动跳伞标点。无标点只短探一次，不无限旋转或盲走。
        search_start = None
        search_step = 0
        next_status = 0.
        next_detection = 0.
        next_overlay = 0.
        marker_logged = False
        next_distance_log = 0.
        engagement_interval = .008 if training else .025
        previous_pin = None

        def marker_x(frame, distance):
            nonlocal previous_pin
            x = self.find_target_on_compass(frame)
            if (x is None and not training and houses is not None and houses.active and not houses.coarse
                    and distance is not None and math.isfinite(distance) and distance >= 0):
                x = dim_compass_pin(frame)
            # 训练岛只在小地图有测距、连续两帧场景图钉一致时补偿罗盘。
            if (x is None and training and houses is not None and (houses.active or houses.at_house)
                    and distance is not None and math.isfinite(distance) and distance >= 0):
                pin = scene_pin_x(frame)
                if pin is not None:
                    previous_pin = (captured_at, pin)
                    if last_pin and 0 < captured_at-last_pin[0] <= .45 and abs(pin-last_pin[1]) <= 80:
                        return pin
            return x

        def same_building(previous, current):
            context, start, before = previous
            new_context, end, box = current
            return (context == new_context and 0 < end-start <= .45
                    and all(abs(box[k]-before[k]) <= .20 * before[size]
                            for k, size in (('x', 'w'), ('y', 'h'), ('w', 'w'), ('h', 'h'))))

        combat_frame = None
        bag_retry_at = None
        if training:
            print('靶场：先接近屋顶初标，再以原标点放大地图，精标同一栋房屋后找门。' if houses else
                  '靶场：立即识别厕所和门；有罗盘黄点时可导航，无黄点时短探后停步观察。')
            if not getattr(self, 'solo_enabled', False):
                print('靶场：未勾选「单排自动拾枪/开火」，不会自动开火。')
        else:
            print('地面导航：先接近跳伞区域标，再放大地图选择房区。' if houses else
                  '地面导航：优先接近画面中的厕所和门，未发现建筑时跟随标点。')

        with self._input_lock:
            self._ensure_keys_released()
            self._ground_keys = keys_pressed
        try:
            if not self._wait_for_game_input():
                return
            solo = None
            entrance = OpenEntrance()
            dodge = DamageDodge()
            fpp = self._load_img('damage_first_person.png') if formal_solo else None
            if fpp is not None:
                fpp = cv2.cvtColor(fpp, cv2.COLOR_BGR2GRAY)
            circle_runner = None if training else getattr(self, '_circle_runner', None)
            if circle_runner is not None:
                circle_runner.outside = 0
                circle_runner.next_check = 0.
            resource_walker = None if training else getattr(self, '_resource_walker', None)
            if resource_walker is not None:
                resource_walker.reset()
                resource_walker.mark_executed(getattr(self, 'current_target_id', None))
            damage_runner = None if training else getattr(self, '_damage_runner', None)
            use_damage_mode = damage_runner is not None and damage_runner.enabled()
            if use_damage_mode:
                damage_runner.reset()
            # 单排只在确认武器和目标后点射，不插入无条件落地左键。
            self._landing_pending = not (training or single) and getattr(self, 'landing_click', False)
            self._landing_map_open = self._landing_map_down = False
            if self._landing_pending:
                self._next_landing_click = time.monotonic() + self.landing_interval
            while self.running:
                # 任何提前 continue 的一帧（菜单、暂停、交互等）都打断画面跟踪。
                previous_search, last_search = last_search, None
                previous_building, last_building = last_building, None
                previous_lane, last_lane = last_lane, None
                if not checked_wall:
                    walls.invalidate()
                checked_wall = False
                if self.is_paused:
                    stop_all()
                    recently_opened = 0.
                    leaving = probe = None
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
                    # 反应时间放在复核前，不拿延迟前的推门提示按 F。
                    if confirming_push:
                        self._human_react()
                    else:
                        time.sleep(humanize.lognormal_delay(0.1, 0.3, 0.06, 0.18))
                captured_at = time.monotonic()
                if combat_frame is not None:
                    houses.exclude_combat_time(captured_at - combat_frame)
                    combat_frame = None
                last_pin, previous_pin = previous_pin, None
                game_img, current_window_info = self.capture_game_screen()
                if not self._ground_input_allowed():
                    continue
                if game_img is None:
                    entrance = OpenEntrance()
                    dodge = DamageDodge()
                    leaving = probe = None
                    if entry or bot_state == 'VERIFY_DOOR':
                        entry, bot_state, confirming_push = None, 'COMPASS_RUSH', False
                    if solo:
                        solo.previous = solo.reload_sample = None
                    stop_all()
                    time.sleep(0.05)
                    continue
                current_f_score = 0.0

                if self.handle_endgame(game_img, current_window_info, moving=True):
                    self.has_marked_this_match = False
                    stop_all()
                    break

                generation = getattr(self, '_pause_generation', 0)
                if generation != door_generation:
                    door_generation = generation
                    entrance = OpenEntrance()
                    dodge = DamageDodge()
                    leaving = probe = None
                    entry_view = None
                    recently_opened = 0.
                    if entry or bot_state == 'VERIFY_DOOR':
                        entry, bot_state, confirming_push = None, 'COMPASS_RUSH', False
                    if formal_solo:
                        solo = None
                    stop_all()
                    continue  # 截图期间暂停又恢复时，不用跨代画面启动避让或换弹。
                hand = None
                if formal_solo:
                    # 先看扣血和弹药，再决定是否开图、搜包或等待人物模型。
                    menu = cursor_visible()
                    fresh = 0 <= time.monotonic()-captured_at <= .32
                    dodge_action = dodge.update(game_img, captured_at, menu=menu, fresh=fresh)
                    if menu or not fresh:
                        entrance = OpenEntrance()
                        if solo:
                            solo.reload_sample = None
                    if dodge_action == 'stop':
                        stop_all()
                        continue
                    if dodge_action == 'start':
                        stop_all()
                        entry = leaving = probe = entry_view = None
                        entrance = OpenEntrance()
                        confirming_push = False
                        recently_opened = 0.
                        bot_state = 'AFK' if room is not None else 'COMPASS_RUSH'
                        if solo:
                            solo.previous = solo.reload_sample = None
                        print('单排：检测到扣血，暂停标点，短暂侧移避让。')
                    if dodge_action in ('start', 'move'):
                        if room is None:
                            move_ground('w', 'shift', dodge.side)
                        else:
                            move_ground(dodge.side)
                        if houses is not None and room is None:
                            combat_frame = captured_at
                        time.sleep(.035)
                        continue
                    if not menu:
                        hand = combat_state(game_img)
                        if solo:
                            solo.update_hand(hand, captured_at)
                    if (not menu and fresh and entry is None and leaving is None and probe is None
                            and bot_state not in ('VERIFY_DOOR', 'ITEM_PICKUP') and captured_at >= recheck_entry_at):
                        if hand == 'reload':
                            if solo is None or solo.observer is not self.observer:
                                solo = None
                                self._observe_frame(game_img)
                                if self.observer and not self.observer.stop.is_set():
                                    solo = SoloPlay(self, self.observer)
                                    solo.update_hand(hand, captured_at)
                            if solo and solo.reload_if_needed(captured_at, stop_all):
                                time.sleep(.035)
                                continue
                        if (houses is not None and room is None and captured_at >= clear_door_until
                                and entrance.update(game_img, captured_at, hand) and not doors.read(game_img)):
                            stop_all()
                            entrance = OpenEntrance()
                            entry = DoorEntry(captured_at, inspecting=True)
                            print('单排：地面由亮转暗且连续看到室内，停步复核敞口入口。')
                            continue
                if captured_at < recheck_entry_at:
                    stop_all()
                    time.sleep(.1)
                    continue
                if leaving is not None:
                    if cursor_visible():
                        stop_all()
                        leaving = None
                        continue
                    action = leaving.update(doors.read(game_img), captured_at, game_img)
                    if action in ('walk', 'reverse', 'approach'):
                        move_ground('s' if action == 'reverse' else 'w')
                    else:
                        stop_all()
                    if action == 'open':
                        if (cursor_visible() or door_generation != getattr(self, '_pause_generation', 0)
                                or not self._ground_interact()):
                            leaving = None
                    elif action == 'turn':
                        self.rotate_mouse_raw(650, 0, duration=.2, sway=False)
                    elif action == 'aim':
                        self.rotate_mouse_raw(leaving.aim_dx, 0, sway=False)
                    elif action == 'realign':
                        self.rotate_mouse_raw(-650 * leaving.turns, 0, duration=.25, sway=False)
                    elif action == 'retry':
                        exit_retry_at = captured_at + 3
                        print('转移：未确认出口，停步重新检查安全区。')
                        leaving = None
                    elif action == 'outside':
                        leaving = None
                        if resource_walker is not None:
                            resource_walker.record_inventory(room.inventory)
                        room = entry_view = None
                        print('转移：已确认离屋，恢复导航。')
                        if houses is not None and houses.at_house:
                            houses.finish_house(captured_at)
                        clear_door_until = captured_at + 4
                        bot_state = 'COMPASS_RUSH'
                        if circle_runner is not None:
                            circle_runner.next_check = captured_at + 12
                        if resource_walker is not None:
                            resource_walker.next_check = captured_at + 20
                        last_valid_tx_time = time.time() - 1
                        compass_aim.reset()
                        compass_sweep.reset()
                    time.sleep(.05)
                    continue

                if probe is not None:
                    # 搜索只沿本次实际穿门的路线进行；中断后作废，不跨菜单续按方向键。
                    if (room.expired(captured_at) or cursor_visible() or not solo.active()
                            or solo.observer is not self.observer):
                        stop_all()
                        probe = None
                        continue
                    action = probe.update(game_img, captured_at)
                    if action in ('w', 's'):
                        move_ground(action)
                    else:
                        stop_all()
                        if action == 'loot':
                            print('背包：已在室内换位，重新检查附近物品。')
                            inventory = solo.loot(room_search=True, keep_hands=True)
                            if inventory is None:
                                probe = None
                            else:
                                room.inventory = inventory
                        else:
                            probe = None
                    time.sleep(.04)
                    continue

                # 单排搜索后关包守房；未启用单排时保留原有的守房背包流程。
                if room is not None and not single:
                    stop_all()
                    strategy = getattr(self, 'strategy', None)
                    stay_expired = room.expired(captured_at)
                    check_circle = (stay_expired or (circle_runner is not None and strategy is not None
                                    and strategy.circle_loop and strategy.circle_entry_mode != '原地等死'
                                    and captured_at >= circle_runner.next_check))
                    if room.hold(self, game_img, captured_at, solo=single, check_circle=check_circle):
                        time.sleep(.12)
                        continue

                if (houses is not None and houses.at_house and room is None and entry is None
                        and not confirming_push and captured_at >= houses.entry_until):
                    stop_all()
                    houses.finish_house(captured_at)
                    bot_state = 'COMPASS_RUSH'
                    confirming_push = False
                    recently_opened = 0.
                    push_attempts = 0
                    print('导航：本栋未确认进屋，停止找门。' + ('准备另选屋顶。' if houses.remaining else '已无重试次数。'))

                if (entry is None and houses is not None and bot_state == 'COMPASS_RUSH'
                        and captured_at >= dodge.map_safe_at and houses.due(captured_at)):
                    stop_all()
                    if training:
                        if cursor_visible() and self.training_map_vision.locate(game_img, current_window_info) is None:
                            time.sleep(.1)
                            continue
                        if not self.prepare_training_map(houses):
                            break
                        compass_aim.reset()
                        compass_sweep.reset()
                        search_start = None
                        marker_logged = False
                        continue
                    if cursor_visible() and (formal_solo or not self.find_image(game_img, 'naozhong')[0]):
                        time.sleep(.1)
                        continue
                    landing_map = LandingMap(self, watch_damage=formal_solo)
                    try:
                        target = landing_map.remark(houses)
                    except (cv2.error, win32api.error, OSError) as exc:
                        print(f'落地：地图识别或输入失败，不追旧点：{exc}')
                        target = None
                    now = time.monotonic()
                    if landing_map.interrupted:
                        dodge.map_hit(now)
                        continue  # 中断不消耗标点次数；下一张无光标的新帧才移动。
                    houses.marked(target, now, map_retry=True)
                    if not houses.coarse:
                        self.initial_target_coords = self.best_jump_point_coords = None
                        self.current_target_id = target.point_id if target else None
                    if resource_walker is not None:
                        resource_walker.mark_executed(self.current_target_id)
                        resource_walker.next_check = now + 15
                    if circle_runner is not None:
                        circle_runner.next_check = now + 8
                    compass_aim.reset()
                    compass_sweep.reset()
                    last_valid_tx_time = time.time() - 1
                    continue  # 地图帧和开图前的地面帧均已失效

                # 常规找门仍须到达精标楼前；敞口入室已在上方单独复核。
                waiting_for_house = houses is not None and not houses.at_house
                # 跑圈：只在非靶场、没有打开背包/菜单/鼠标时，按间隔检查一次安全区。
                navigating_ground = entry is None and bot_state in ('COMPASS_RUSH', 'RUNNING')
                approaching_area = (houses is not None and houses.coarse and (houses.active or houses.remaining > 0)
                                    and bot_state == 'COMPASS_RUSH')
                if (captured_at >= dodge.map_safe_at and not approaching_area and circle_runner is not None
                        and (navigating_ground or bot_state == 'AFK') and not cursor_visible()):
                    try:
                        if circle_runner.tick(captured_at, shelter=bot_state == 'AFK'):
                            if resource_walker is not None:
                                resource_walker.next_check = max(resource_walker.next_check, circle_runner.next_check)
                            # 转移终点是区域标，不是已到达的房屋；不能让沿途建筑直接接管。
                            houses = HouseRoute.from_waypoint(circle_runner.last_waypoint, time.monotonic())
                            stop_all()
                            if bot_state == 'AFK':
                                leaving = ShelterExit(time.monotonic(), entry_view)
                            else:
                                bot_state = 'COMPASS_RUSH'
                                last_valid_tx_time = time.time()
                            continue
                    except Exception as exc:
                        print(f'跑圈流程异常，已跳过本轮：{exc}')
                        stop_all()
                        continue
                    if circle_runner.screen_changed:
                        if formal_solo and circle_runner.hit_on_map is True:
                            dodge.map_hit(time.monotonic())
                        # 即使没有标点，开关地图后本轮地面帧也已失效。
                        stop_all()
                        if solo:
                            solo.previous = None
                        continue

                # 补点：地面阶段按间隔走下一个未执行的资源点（空包/强制补点）。
                following_house = houses is not None and (houses.active or houses.at_house or houses.remaining > 0)
                # 第一次圈外读数到复查期间，补点不能覆盖进圈方向。
                outside = circle_runner is not None and circle_runner.outside > 0
                if (captured_at >= dodge.map_safe_at and not following_house and not outside and navigating_ground
                        and resource_walker is not None and not cursor_visible()):
                    try:
                        if resource_walker.tick(captured_at):
                            point = resource_walker.last_target
                            houses = HouseRoute.from_waypoint((point['x'], point['y']), time.monotonic())
                            stop_all()
                            entry = None
                            bot_state = 'COMPASS_RUSH'
                            last_valid_tx_time = time.time()
                            continue
                    except Exception as exc:
                        print(f'补点流程异常，已跳过本轮：{exc}')
                        stop_all()
                        continue
                    if resource_walker.screen_changed:
                        if formal_solo and resource_walker.hit_on_map is True:
                            dodge.map_hit(time.monotonic())
                        stop_all()
                        if solo:
                            solo.previous = None
                        continue

                # 打伤害：开启后在安全空档按间隔扫描目标并点射。
                # 单排先确认武器并等换弹结束；两种战斗流程不能交替点射。
                close = hand in ('hands', 'empty', 'throwable', 'reload')
                armed = not single or (solo and solo.can_shoot() and captured_at >= solo.next_fire)
                if navigating_ground and use_damage_mode and armed and not cursor_visible():
                    try:
                        acted = damage_runner.tick(captured_at, game_img)
                        if damage_runner.discard_frame:
                            stop_all()
                            continue
                        if acted:
                            stop_all()
                            entry = None
                            bot_state = 'COMPASS_RUSH'
                            last_valid_tx_time = time.time()
                            continue
                    except Exception as exc:
                        print(f'打伤害流程异常，已跳过本轮：{exc}')
                        damage_runner.next_scan = time.monotonic() + damage_runner.scan_interval
                        stop_all()
                        continue

                if self._landing_pending and bot_state == 'ITEM_PICKUP':
                    self._landing_pending = False
                if cursor_visible():
                    stop_all()
                    if entry is not None and not entry.interrupt(captured_at):
                        entry = None
                    if bot_state == 'VERIFY_DOOR':
                        bot_state, confirming_push = 'COMPASS_RUSH', False
                    solo = None
                    if captured_at >= next_status:
                        print('地面：检测到鼠标光标，请关闭背包、地图或菜单。')
                        next_status = captured_at + 4
                    time.sleep(.08)
                    continue
                # 推门提示优先于背包、目标对齐及物品冷却。只在连续两帧读到推门时操作。
                if bot_state == 'AFK':
                    # 到时后由 ShelterExit 根据门提示核验出口，不盲目穿墙或向外走。
                    stop_all()
                    if room is not None and room.expired(captured_at) and captured_at >= exit_retry_at:
                        print(f'守房：已停留 {ROOM_STAY_SECONDS:.0f} 秒，开始核验出口并转移。')
                        leaving = ShelterExit(time.monotonic(), entry_view)
                        continue
                    if not single:
                        time.sleep(.2)
                        continue
                prompt = (None if waiting_for_house or bot_state in ('ITEM_PICKUP', 'AFK')
                          or captured_at < clear_door_until else doors.read(game_img))
                if entry is not None:
                    action = entry.update(prompt, time.monotonic(), game_img)
                    if action == 'walk':
                        set_key('w', True)
                    else:
                        stop_all()
                    if action in ('cancel', 'retry', 'blocked'):
                        if action == 'blocked':
                            print('门框两侧未移动，停止顶墙，侧移后重新找门。')
                            key = 'd' if last_offset > 0 else 'a'
                            set_key(key, True)
                            try:
                                self._wait_while_running(.22)
                            finally:
                                stop_all()
                        entry = None
                        bot_state = 'COMPASS_RUSH'
                        clear_door_until = time.monotonic() + .45
                    elif action == 'turn':
                        self.rotate_mouse_raw(260, 0, duration=.15, sway=False)
                    elif action == 'close':
                        if (cursor_visible() or door_generation != getattr(self, '_pause_generation', 0)
                                or not self._ground_interact()):
                            entry, bot_state = None, 'COMPASS_RUSH'
                            continue
                        print('穿门后连续确认室内和关闭门提示，已按一次交互键，等待反馈。')
                    elif action == 'inside':
                        push_attempts = 0
                        recently_opened = 0.
                        print(f'已确认进入室内，停止导航并开始守房（最长 {ROOM_STAY_SECONDS:.0f} 秒）。')
                        # 只有亲自直穿门槛才知道门在身后；室内启动、转身和恢复不推测方向。
                        entry_view = (room_view(game_img) if entry.started is not None and not entry.turns
                                      and entry.phase != 'recover' else None)
                        exit_retry_at = 0.
                        entry, solo = None, None
                        # 保留房区路线；安全区有要求时由 CircleRunner 的新标点接管。
                        room = RoomInventory(captured_at)
                        bot_state = 'AFK'
                        self._landing_pending = False
                        if circle_runner is not None:
                            circle_runner.outside = 0
                            circle_runner.next_check = captured_at + 8
                    time.sleep(.04)
                    continue
                if bot_state == 'VERIFY_DOOR' and confirming_push:
                    # 门的复核不依赖人物观察器或背包状态，也不在两帧之间开图。
                    confirming_push, bot_state = False, 'COMPASS_RUSH'
                    stop_all()
                    if (prompt != 'push' or cursor_visible()
                            or door_generation != getattr(self, '_pause_generation', 0)):
                        continue
                    if self._ground_interact():
                        print('连续确认推门提示，已按交互键开门。')
                        push_attempts += 1
                        door_retry_at = time.monotonic() + 1.5
                        recently_opened = time.monotonic() + 4.
                        entry = DoorEntry(time.monotonic(), pushed=True)
                    continue
                if prompt == 'close' and bot_state != 'VERIFY_DOOR':
                    stop_all()
                    if solo:
                        solo.previous = None
                    approaching = (houses is not None or bot_state in ('RUNNING', 'CIRCLING', 'APPROACH_DOOR')
                                   or recently_opened > captured_at) and not indoors(game_img)
                    if houses is not None and not approaching:
                        # 站在敞开的门边但朝向不明：既不往外走，也不跳过穿门核验直接搜包。
                        time.sleep(.05)
                        continue
                    entry = DoorEntry(time.monotonic(), approaching=approaching)
                    continue
                # 无自动路线时可能启动于室内；跟标找房时不能仅凭楼间阴影就开始搜包。
                if (not prompt and houses is None and bot_state == 'COMPASS_RUSH'
                        and captured_at >= clear_door_until and indoors(game_img)):
                    stop_all()
                    entry = DoorEntry(captured_at, inspecting=True)
                    continue
                if captured_at >= recently_opened and prompt != 'push' and bot_state != 'ITEM_PICKUP':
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
                    continue
                overlay_enabled = getattr(self, 'yolo_overlay_enabled', False)
                people = []
                self._observe_frame(game_img, training=training)
                if self._landing_pending and bot_state not in ('VERIFY_DOOR', 'ITEM_PICKUP', 'AFK'):
                    self._landing_tick(captured_at)
                if single:
                    observer = self.observer
                    if not observer or observer.stop.is_set():
                        if training and self.observe_error:
                            print('靶场：人物观察器未能启动，停止测试，请检查上方错误。')
                            break
                        stop_all()
                        solo = None
                        time.sleep(.08)
                        continue
                    if (solo is None or solo.observer is not observer) and bot_state != 'VERIFY_DOOR':
                        solo = SoloPlay(self, observer)
                        if not training:
                            solo.update_hand(hand, captured_at)
                        if training:
                            stop_all()
                            if bot_state == 'ITEM_PICKUP':
                                continue
                            solo.loot(check_only=houses is not None and room is None)
                            bag_retry_at = None if solo.weapon else time.monotonic() + 2
                            if not solo.weapon:
                                solo.next_loot = 0.
                            continue
                    # 每次入室只启动一次搜索，菜单关闭、恢复和计时不重启。
                    if not training and room is not None and not room.checked:
                        stop_all()
                        room.checked = True
                        room.inventory = solo.loot(room_search=True)
                        if (entry_view is not None and room.inventory is not None
                                and not room.inventory.equipped and not room.inventory.weapon_conflict
                                and not room.inventory.nearby):
                            probe = RoomProbe(entry_view)
                        continue
                    if bot_state in ('VERIFY_DOOR', 'ITEM_PICKUP'):
                        if solo:
                            solo.previous = None
                    elif training and bag_retry_at is not None and not solo.weapon and captured_at >= bag_retry_at:
                        stop_all()
                        print('靶场：尚未确认主武器，重新核对背包。')
                        solo.loot(check_only=houses is not None and room is None)
                        bag_retry_at = None if solo.weapon else time.monotonic() + 15
                        continue
                    elif ((training or bot_state in ('COMPASS_RUSH', 'AFK')
                           or (close and bot_state in ('RUNNING', 'CIRCLING', 'APPROACH_DOOR')))
                          and captured_at >= next_detection
                          and (close or self.observe_enabled or (training and overlay_enabled)
                               or (solo.can_shoot() and not use_damage_mode))):
                        if close:
                            people = observer.detect(game_img, captured_at, close=True)
                        else:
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
                        if training and captured_at >= next_status:
                            status = f'已确认 {solo.weapon[1]}' if solo.weapon else '未确认主武器，仅观察'
                            print(f'靶场：{status}，本帧人物候选 {len(people)}；需连续确认并对准才点射。')
                            next_status = captured_at + 4
                        if close:
                            first_person = match_hud_template(game_img, current_window_info, fpp,
                                                              (670, 950, 760, 1040), .80) is not None
                            engaged = solo.close_combat(people, game_img.shape, captured_at, stop_all,
                                                        hand, first_person=first_person)
                        else:
                            engaged = not use_damage_mode and solo.can_shoot() and solo.engage(
                                people, game_img.shape, captured_at, stop_all)
                        if engaged and houses is not None and room is None:
                            combat_frame = captured_at
                        if engaged or bot_state == 'AFK':
                            # 接管镜头后不再跑建筑模型；人物框只用于调试显示。
                            if overlay_enabled and captured_at >= next_overlay:
                                self._show_detections([], people, current_window_info)
                                next_overlay = captured_at + .10
                            time.sleep(engagement_interval if engaged else .08)
                            continue
                if bot_state == 'AFK':
                    time.sleep(.1)
                    continue
                h, w = game_img.shape[:2]
                center_x = w / 2

                # 只有未跟标的靶场允许沿途拾取；正式局仅响应上方已核验的门提示。
                # ==========================================
                if (training and houses is None and captured_at >= clear_door_until
                        and bot_state not in ("VERIFY_DOOR", "ITEM_PICKUP", "AFK")):
                    ignore_f = captured_at < next_item_check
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
                        continue
                # ==========================================
                # YOLO 视觉逻辑
                # ==========================================
                toilet_box, valid_door_box = None, None
                overlay_boxes = None
                if overlay_enabled and captured_at >= next_overlay and (self.yolo_model is not None or people):
                    # 调试框独立于导航/拾取状态运行，区域标跟随、背包等阶段也能看见识别结果。
                    # 不沿用动作识别的 classes=[0,1]/conf=0.5 限制，便于调整模型时检查
                    # 其他类别和低置信度候选框。0.05 是叠加调试的显示下限。
                    overlay_boxes = list(self._detections(game_img, conf=0.05, classes=None)) if self.yolo_model is not None else []
                    self._show_detections(overlay_boxes, people, current_window_info)
                    next_overlay = captured_at + .10

                looking_for_building = (waiting_for_house and houses.visual_fallback and not houses.remaining
                                        and bot_state == 'COMPASS_RUSH' and room is None)
                scan_buildings = not waiting_for_house or looking_for_building
                if scan_buildings and self.yolo_model is not None and bot_state not in ["VERIFY_DOOR", "ITEM_PICKUP", "AFK"]:
                    toilet_boxes, door_boxes = [], []
                    boxes = ([row for row in overlay_boxes
                              if int(row[5]) in (getattr(self, 'toilet_class_id', 0),
                                                 getattr(self, 'door_class_id', 1))
                              and float(row[4]) >= 0.5]
                             if overlay_boxes is not None else list(self._detections(game_img)))
                    if self.observer is not None:
                        self.observer.note_scene(boxes, w)
                    for x1, y1, x2, y2, conf_val, cls_id in boxes:
                        tx, ty, th, tw = (x1 + x2) / 2, (y1 + y2) / 2, y2 - y1, x2 - x1
                        if tx > w * 0.8 and ty > h * 0.6: continue
                        if cls_id == getattr(self, 'toilet_class_id', 0) and conf_val > 0.55:
                            if th > h * 0.04 or tw > w * 0.04:
                                toilet_boxes.append({'x': tx, 'y': ty, 'h': th, 'w': tw})
                        elif cls_id == getattr(self, 'door_class_id', 1) and conf_val > 0.55:
                            if bot_state == "CIRCLING" and abs(tx - center_x) > 600:
                                continue
                            box = dict(x=tx, y=ty, h=th, w=tw)
                            stairs = stair_center(game_img, box) if houses is not None else None
                            if stairs is not None:
                                box['stairs'] = stairs
                            if stairs is not None or door_candidate(x1, y1, x2, y2, h):
                                door_boxes.append(box)

                    if houses is not None:
                        # 罗盘已对准所标屋顶，不能让侧面更大的门框抢走这一栋。
                        toilet_box, valid_door_box = marked_entrance(
                            toilet_boxes, door_boxes, w, approaching=bot_state != 'CIRCLING')
                    else:
                        toilet_box = max(toilet_boxes, key=lambda b: b['w'] * b['h'], default=None)
                        valid_door_box = max(ground_level_doors(door_boxes), key=lambda b: b['w'] * b['h'], default=None)

                    if bot_state == "COMPASS_RUSH" and toilet_box and not valid_door_box:
                        if abs(toilet_box['x'] - center_x) > 800:
                            toilet_box = None

                if houses is not None and houses.at_house and captured_at >= clear_door_until:
                    last_search = (houses.search, generation, game_img.shape)
                    if previous_search != last_search:
                        door_track = DoorTrack()
                    valid_door_box = door_track.update(game_img, valid_door_box, captured_at)

                found = None
                if (scan_buildings and captured_at >= clear_door_until and not route.until
                        and bot_state in ('COMPASS_RUSH', 'RUNNING', 'CIRCLING', 'APPROACH_DOOR')
                        and not valid_door_box):
                    checked_wall = True
                    context = (generation, bot_state, last_search, current_window_info)
                    found = walls.update(game_img, captured_at, time.monotonic(), context)
                    if found and houses is not None and bot_state != 'CIRCLING':
                        wall, opening = found
                        wall, opening = marked_entrance([wall], [opening] if opening else [], w, approaching=True)
                        found = (wall, opening) if wall else None
                    if found:
                        toilet_box, valid_door_box = found
                        # 本次参考面只确认了建筑，不能把窗框当作入口。
                        if (houses is None and not valid_door_box and bot_state not in ('APPROACH_DOOR', 'CIRCLING')
                                and toilet_box['h'] >= h * .26):
                            stop_all()
                            circle_right = toilet_box['x'] >= center_x
                            circle_start = last_circle_pause_time = time.time()
                            bot_state = 'CIRCLING'
                            print('识别到房屋侧墙，保持距离寻找一层入口。')
                if captured_at < clear_door_until:
                    valid_door_box = toilet_box = None
                if looking_for_building:
                    # 外墙线程已用当前画面复核纹理；模型框必须在连续两张新画面中稳定出现。
                    box = valid_door_box or toilet_box
                    if (time.monotonic() - captured_at > .32 or cursor_visible()
                            or generation != getattr(self, '_pause_generation', 0)):
                        stop_all()
                        continue
                    if box is None or box['h'] < h * .10:
                        # 不按旧黄标前进。中断、障碍或换方向后，必须重新连续确认通路。
                        context = (houses, generation, current_window_info)
                        same_view = (previous_lane and previous_lane[0] == context
                                     and 0 < captured_at - previous_lane[1] <= .45)
                        prefer = previous_lane[2] if same_view else None
                        lane = None
                        if (captured_at >= clear_door_until and not doors.read(game_img)
                                and not indoors(game_img)):
                            lane = open_landing_lane(game_img, prefer)
                        if (lane is None or time.monotonic() - captured_at > .32 or cursor_visible()
                                or generation != getattr(self, '_pause_generation', 0)):
                            stop_all()
                        elif lane != prefer:
                            stop_all()
                            last_lane = (context, captured_at, lane)
                        elif keys_pressed['w'] and houses.walked_open_lane(captured_at, captured_at - previous_lane[1]):
                            stop_all()
                        else:
                            last_lane = (context, captured_at, lane)
                            if recover(game_img, captured_at, keys_pressed['w'], allow_vault=False):
                                continue
                            move_ground('w', lane if lane != 'w' else None)
                        time.sleep(.04)
                        continue
                    stop_all()
                    if not found:
                        context = (houses, generation, current_window_info, valid_door_box is not None)
                        last_building = (context, captured_at, box)
                        if not previous_building or not same_building(previous_building, last_building):
                            continue
                    houses.start_visual_search(captured_at)
                if houses is not None and houses.at_house:
                    # 精标路线每帧先查 F，再决定是否前进或横移。不要进入无标模式的
                    # 长按顶门、丢框回罗盘或阻塞式绕桩，转角暂时丢框也保留本栋进度。
                    offset = pin = None
                    if not houses.visual_fallback:
                        offset = (training_radar_offset(game_img, self.radar_templates, roof=True) if training
                                  else self._radar_offset(game_img, roof=True))
                        distance = math.hypot(*offset) if offset is not None else None
                        pin = marker_x(game_img, distance)
                    search = houses.search
                    # 标记与玩家圆点重叠时，小地图模板可能失配。只用场景标佐证方向，
                    # 不伪造小地图距离，也不允许未到楼前用此分支接管路线。
                    near_pin = (not training and pin is not None and offset is None and captured_at - search.last_near > 3.5
                                and near_roof_pin(game_img, pin))
                    approaching = search.approaching
                    error, longitudinal, sideways = search.step(
                        captured_at, w, h, pin, toilet_box, valid_door_box, offset, near_pin=near_pin,
                        strafing=keys_pressed['d'] and not route.until)
                    bot_state = 'CIRCLING' if search.circling else 'RUNNING'
                    if error is None:
                        stop_all()
                    else:
                        if approaching != search.approaching or not (longitudinal == 'w' or sideways):
                            # 切换目标、原地转向或后退定距都应取消旧脱困动作。
                            route.reset()
                        elif recover(game_img, captured_at, keys_pressed['w'] or keys_pressed['d'],
                                     allow_vault=longitudinal == 'w' and abs(error) <= 60
                                     and not (valid_door_box and 'stairs' in valid_door_box)):
                            last_search = None
                            continue
                        last_offset = error
                        steer(door_aim if search.approaching else visual_aim, error)
                        walk = search.approaching and longitudinal == 'w'
                        move_ground('ctrl' if walk else None, longitudinal, 'd' if sideways else None)
                    time.sleep(.04)
                    continue
                if valid_door_box:
                    last_offset = valid_door_box['x'] - center_x
                if toilet_box:
                    last_wall_offset = toilet_box['x'] - center_x
                target_focus = valid_door_box if valid_door_box else toilet_box

                if valid_door_box: global_last_door_time = time.time()

                if target_focus:
                    search_start = None
                    global_last_seen_time = time.time()
                    curr_t = time.time()
                    t_name = "大门" if valid_door_box else "房屋"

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

                if houses is None and bot_state in ('COMPASS_RUSH', 'RUNNING'):
                    if recover(game_img, captured_at, keys_pressed['w']):
                        continue

                if bot_state == "COMPASS_RUSH":
                    # 静步只用于对门，换楼跟标时先松开 Ctrl，再判断是否需要脱困。
                    set_key('ctrl', False)
                    # 两次跟标都要连续测距。精标还需先对准，避免在多栋楼之间选错入口。
                    landing = not training and houses is not None and (not houses.coarse or houses.retry_jump)
                    dist = None if training and houses is None else self.get_radar_distance(
                        game_img, training=training, landing=landing)
                    if training and houses is not None and houses.active and captured_at >= next_distance_log:
                        reading = '未知' if dist is None else f'{dist:.1f} 像素'
                        stage = '初标' if houses.coarse else '精标'
                        print(f'靶场：{stage}小地图距离 {reading}。')
                        next_distance_log = captured_at + 5
                    tx_compass = marker_x(game_img, dist)
                    if houses is not None:
                        visible = tx_compass is not None
                        aligned = visible and abs(tx_compass - center_x) <= 60
                        following = houses.follow(captured_at, dist, visible, aligned=aligned)
                        if not following or not visible or houses.near_since is not None:
                            stop_all()
                            time.sleep(.05)
                            continue
                        # 步行也需要脱困。先复核当前标点，丢标、到达或停止时绝不续按脱困键。
                        moving = keys_pressed['w']
                        progressing = houses.advanced and captured_at - houses.progress < 1.5
                        if recover(game_img, captured_at, moving and not progressing,
                                   stuck=moving and houses.stalled, allow_vault=aligned):
                            continue
                    if tx_compass is not None:
                        if training and not marker_logged:
                            print('靶场：已确认黄标，开始跟随标点移动。')
                            marker_logged = True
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
                            set_key('w', True)
                            # 长跑接近精标时延续疾跑到 30 像素；近处起步仍不加速，避免越标和反复切换。
                            keep_sprint = is_sprinting and houses is not None and not training and not houses.coarse
                            slow_radius = 30 if keep_sprint else 45
                            is_sprinting = not (houses is not None and (not training or not houses.coarse)
                                                and dist is not None and dist <= slow_radius)
                            set_key('shift', is_sprinting)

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
                            # 非房区导航也不能在丢标后无限旋转。
                            if time_since_last_seen >= 7:
                                time.sleep(.05)
                                continue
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
                        lost = time.time() - global_last_seen_time
                        if lost > .36 or abs(last_wall_offset) > 100:
                            stop_all()
                        if lost < .45 and abs(last_wall_offset) > 100:
                            steer(visual_aim, last_wall_offset)
                        if lost >= 1.5:
                            bot_state = 'COMPASS_RUSH'
                        time.sleep(.04)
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
                        if time.time() - global_last_seen_time >= .42:
                            stop_all()
                        if time.time() - global_last_seen_time >= 1.5:
                            bot_state = 'COMPASS_RUSH'
                        time.sleep(.04)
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

                    if self.yolo_model is not None and time.time() - last_circle_pause_time > 4.0:
                        stop_all()
                        for _ in range(12):
                            if self.is_paused: time.sleep(0.1); continue
                            if self.check_interrupt(): break
                            c_img, _ = self.capture_game_screen()
                            if c_img is None: continue
                            
                            t_cx = None
                            found_door_in_pause = False
                            for x1, y1, x2, y2, conf_val, cls_id in self._detections(c_img):
                                if (cls_id == getattr(self, 'door_class_id', 1) and conf_val > .55
                                        and door_candidate(x1, y1, x2, y2, c_img.shape[0])):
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

                    if time.time() - circle_start > 15.0:
                        clear_door_until = time.monotonic() + 2.
                        print("\n⚠️ 绕桩超过15秒未发现门，强行切回罗盘带离...")
                        stop_all()
                        bot_state = "COMPASS_RUSH"

                elif bot_state == "APPROACH_DOOR":
                    if last_action_log == "":
                        self.door_height_reached = False

                    if not valid_door_box:
                        time_since_lost = time.time() - global_last_door_time

                        if time_since_lost > .35 or abs(last_offset) > 38 or not has_aligned_door:
                            stop_all()
                        if time_since_lost < .45 and abs(last_offset) > 38:
                            steer(door_aim, last_offset)
                        if time_since_lost >= 2.2:
                            self.door_height_reached = False
                            bot_state = 'RUNNING' if toilet_box else 'COMPASS_RUSH'
                            last_action_log = ''
                        time.sleep(.04)
                        continue
                    else:
                        diff_door = valid_door_box['x'] - center_x
                        door_h = valid_door_box['h']  
                        aspect_ratio = valid_door_box['w'] / door_h  
                        
                        if door_h >= 225:
                            self.door_height_reached = True
                        has_reached_height = getattr(self, 'door_height_reached', False)
                        # 窄门的横向容差随门宽收紧，先对正再迈步。
                        dynamic_brake_limit = max(38, min(110, round(valid_door_box['w'] * .38)))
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
                    # 普通物品 F 的第二帧；若已变成门提示，取消本次拾取。
                    if prompt is not None:
                        stop_all()
                        bot_state = 'COMPASS_RUSH'
                        continue
                    score_f = self._interaction_score(game_img, f_tmpl, verify=True)
                    if score_f > .72:
                        self._human_react()
                        if solo:
                            if time.monotonic() >= solo.next_loot:
                                solo.loot()
                            bot_state = "COMPASS_RUSH"
                        else:
                            bot_state = 'ITEM_PICKUP'
                    else:
                        print(f"   ⚠️ F 提示闪断或误报 (F置信度:{score_f:.2f})，退回罗盘奔袭...")
                        self._ground_press_twice('s')
                        stop_all()
                        bot_state = "COMPASS_RUSH"

                elif bot_state == "ITEM_PICKUP":
                    stop_all()
                    if not self._ground_input_allowed() or cursor_visible():
                        continue
                    print('背包：检查附近物资。')
                    if solo:
                        # 进屋后重新检查附近列表，不受落地时的拾取冷却影响。
                        solo.loot()
                    else:
                        self._ground_press('tab')
                        inventory = pickup_nearby(self, lambda: self._ground_input_allowed() and not self.check_interrupt(),
                                                  self._wait_while_running)
                        # 未确认背包时，光标也可能来自地图或其他菜单。
                        if (inventory is not None and generation == getattr(self, '_pause_generation', 0)
                                and self._ground_input_allowed() and cursor_visible()):
                            self._ground_press('tab')
                    next_item_check = time.monotonic() + 6
                    recheck_entry_at = time.monotonic() + 1.5
                    last_valid_tx_time = time.time() - 1
                    bot_state = 'COMPASS_RUSH'

            # 循环退出后只做清理，不再切换前台、点击或重新校准。
        finally:
            self._landing_pending = False
            self._landing_map_open = self._landing_map_down = False
            walls.close()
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

    def _leave_party(self, info):
        """只在社交页点击一次退队。返回主循环后仍须用新大厅帧确认单人。"""
        vision = self.party_vision

        def social(frame, current):
            tabs = self.mode_vision.detect(frame, current)
            if (tabs and tabs.selected and vision.lobby_status(frame, current) == 'grouped'
                    and ready_status(frame)[0] != 'waiting' and not getattr(self, 'stop_after_match', False)):
                return vision.SOCIAL

        def leave(frame, current):
            if vision.panel_status(frame, current) == 'grouped' and not getattr(self, 'stop_after_match', False):
                return vision.LEAVE

        if not self._click_verified_action(vision.SOCIAL, info, social):
            return True  # 大厅或队列状态已变，丢弃原帧。
        print('大厅组队：检测到队友，正在检查社交页。')
        clicked = closing = solo_seen = False
        for _ in range(32):
            if not self._wait_while_running(.25) or getattr(self, 'stop_after_match', False):
                return False
            if not self._ground_input_allowed():
                continue
            generation = getattr(self, '_pause_generation', 0)
            frame, current = self.capture_game_screen()
            # 页面也可能已被手动关闭。只有回到单人大厅才结束流程，不能重复按 Esc。
            if vision.lobby_status(frame, current) == 'solo':
                tabs = self.mode_vision.detect(frame, current)
                if tabs and tabs.selected:
                    print('大厅组队：已确认只剩自己，重新检查开局设置。')
                    return True
            if closing:
                continue
            status = vision.panel_status(frame, current)
            if status == 'solo' and solo_seen:
                with self._input_lock:
                    if not self._ground_input_allowed() or generation != getattr(self, '_pause_generation', 0):
                        continue
                    self.human_key_tap('esc')
                closing = True
                continue
            solo_seen = status == 'solo'
            if status == 'grouped' and not clicked:
                clicked = self._click_verified_action(vision.LEAVE, current, leave)
                if clicked:
                    print('大厅组队：已点击「离开队伍」，等待队友位清空。')
        print('大厅组队：未能确认已回到单人大厅，请检查社交页，已停止匹配。')
        return False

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
                done = self._prestart.run(window_info, frame=game_img)
            except Exception as exc:
                print(f'开局设置异常，已停止匹配：{exc}')
                self.request_stop()
                return False
            self._prestart_done = bool(done)
            return False  # 无论设置成功还是被打断，都不能拿设置前的截图开始匹配。
        return True

    MAX_MATCH_ATTEMPTS = 3

    def _lobby_button(self, frame, match=None):
        state, point = ready_status(frame)
        if state == 'waiting':
            return 'waiting', 0., None
        found, score, position = match or self.find_image(frame, 'start_btn')
        if found:
            return 'start', score, position
        return state, 0., point

    def _confirm_match_button(self, prior_position, state='start'):
        """只在两帧中都看见同一开始按钮时点击一次；窗口移动以新帧为准。"""
        self._human_react()
        if not self._ground_input_allowed():
            return False
        frame, info = self.capture_game_screen()
        if frame is None or info is None:
            return False
        current, _, pos = self._lobby_button(frame)
        if current != state or pos is None or prior_position is None or math.dist(pos, prior_position) > 12:
            return False
        tabs = self.mode_vision.detect(frame, info)
        if not tabs or tabs.selected != self.strategy.mode_key:
            return False
        if self.party_vision.lobby_status(frame, info) != 'solo':
            self._prestart_done = False
            return False
        if self.strategy.normal_mode and read_map_name(frame) != self.strategy.map_name:
            print('大厅地图：开始前未能复核目标地图，取消本次匹配并重新检查。')
            self._prestart_done = False
            return False
        if not self._ground_input_allowed() or getattr(self, 'stop_after_match', False):
            return False
        return self._human_click(*screen_point(info, *pos)) is not False

    def _allow_match(self):
        if self.damage_gate.state.active:
            self.damage_gate.finish()
            if self.match_log is not None:
                self.match_log.finish('已返回大厅')
            if getattr(self, 'stop_after_match', False):
                print('定时停止：已回到大厅，不再开始下一局。')
                self.request_stop()
                return False
        return True

    def run(self):
        self._tracking_damage = True
        self._match_requested = False
        try:
            # 在匹配前预热，避免落地首次近身检测才装载模型、丢掉最初几秒。
            if getattr(self, 'solo_enabled', False):
                self._solo_model = load_person_model()
                person_rows(self._solo_model, np.zeros((1080, 1920, 3), np.uint8), self._use_cuda, close=True)
            if self.running:
                self._run_auto()
        finally:
            self._solo_model = None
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
            session = getattr(self, 'game_session', None)
            if session is not None:
                session.attach(self.pubg_hwnd)
            self._monitor_focus = True
            self.mid_game_counter = 0
            match_attempts = 0
            matched_from_lobby = False
            target = (getattr(self, 'strategy', None) or StrategySettings()).mode_key
            mode_attempts = mode_waits = party_waits = 0
            lobby_state = None
            watchdog_timer = time.monotonic()
            generation = getattr(self, '_pause_generation', 0)
            while self.running:
                if self.is_paused:
                    if not self._wait_while_running(0):
                        break
                    continue
                # 暂停也可能完全发生在匹配等待或弹窗处理内部，不能计入五分钟超时。
                if generation != getattr(self, '_pause_generation', 0):
                    generation = self._pause_generation
                    watchdog_timer = time.monotonic()

                if not self.pubg_hwnd or not win32gui.IsWindow(self.pubg_hwnd):
                    for attempt in range(1, 4):
                        print(f'游戏窗口失效，重新查找窗口 ({attempt}/3)...')
                        if not self._wait_while_running(2):
                            return
                        if self.bring_pubg_to_front():
                            if session is not None:
                                session.attach(self.pubg_hwnd)
                            watchdog_timer = time.monotonic()
                            break
                    else:
                        print('未能重新连接 PUBG 窗口，停止当前任务。')
                        return
                    continue

                if not self._ground_input_allowed():
                    continue
                if time.monotonic() - watchdog_timer > 300:
                    print('主循环 5 分钟未识别到进展，停止当前任务。')
                    return

                if self.is_waiting_for_jump: time.sleep(1); continue

                game_img, window_info = self.capture_game_screen()
                if not self._ground_input_allowed() or generation != getattr(self, '_pause_generation', 0):
                    continue
                if game_img is None or window_info is None: time.sleep(2); continue
                # 活动中心可能延迟到加载结束后才显示，先于结算、匹配和开地图处理。
                if self.close_activity_popup(game_img, window_info):
                    continue

                # 专属验证框优先于通用结算确认，避免把密码页当作普通弹窗。
                if self.handle_password_input(game_img, window_info):
                    continue
                if self.handle_endgame(game_img, window_info):
                    matched_from_lobby = False
                    self._match_requested = False
                    lobby_state = None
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

                # 只接管已核验模式的开始/准备按钮或已确认的匹配队列。
                f_start, c_start, pos_start = self.find_image(game_img, 'start_btn')
                f_load = not f_start and (self.loading_visible(game_img, window_info)
                                          or self.find_image(game_img, 'loading')[0])
                tabs = None if f_load else self.mode_vision.detect(game_img, window_info)
                if tabs and tabs.selected:
                    state, score, position = self._lobby_button(game_img, (f_start, c_start, pos_start))
                    if state != lobby_state:
                        label = {'start': '可开始', 'ready': '等待准备', 'waiting': '已准备或正在匹配'}
                        print(f'大厅检查：{label.get(state, "未确认准备按钮")}。')
                        lobby_state = state
                    if state == 'waiting':
                        # 已在队列中时绝不能点取消，也不切换模式或执行开局设置。
                        if tabs.selected == target and not getattr(self, '_match_requested', False):
                            if not self._allow_match():
                                break
                            if self.match_log is not None:
                                self.match_log.begin('接管匹配队列')
                            self._match_requested = matched_from_lobby = True
                        if not self._wait_while_running(.8):
                            break
                        continue
                    f_start, c_start, pos_start = state in ('start', 'ready'), score, position
                if f_start or tabs or mode_attempts or mode_waits:
                    if f_start or (tabs and tabs.selected):
                        if not self._allow_match():
                            break
                    # 已在队列时上面直接等待；其余大厅先处理真实队伍，再切模式和做开局设置。
                    if tabs and tabs.selected:
                        party = self.party_vision.lobby_status(game_img, window_info)
                        if party != 'solo':
                            self._prestart_done = False
                            party_waits += 1
                            if party_waits > 20:
                                print('大厅组队：无法确认单人状态，请检查右下角队友栏，已停止匹配。')
                                break
                            if party == 'grouped':
                                if not self._leave_party(window_info):
                                    break
                                matched_from_lobby = self._match_requested = False
                            elif party_waits == 1:
                                print('大厅组队：未看清队友栏，暂不匹配。')
                            if not self._wait_while_running(.5):
                                break
                            continue
                        party_waits = 0
                    if not tabs or tabs.selected != target:
                        self._prestart_done = False
                        if tabs and tabs.switch_to(target):
                            if mode_attempts >= 3:
                                print(f'大厅模式：尝试 3 次仍未切到{MODE_LABELS[target]}，停止匹配。')
                                break
                            mode_attempts += 1
                            clicked = self._switch_lobby_mode(tabs, window_info, target)
                            result = '等待确认' if clicked else '画面变化，取消本次点击'
                            print(f'大厅模式：从{MODE_LABELS[tabs.selected]}切换到{MODE_LABELS[target]} '
                                  f'({mode_attempts}/3)，{result}。')
                            if not self._wait_while_running(1.2):
                                break
                        else:
                            if not mode_waits:
                                print(f'大厅模式：未确认选中项或{MODE_LABELS[target]}标签，暂不点击。')
                            mode_waits += 1
                            if mode_waits >= 20:
                                print('大厅模式：无法确认目标，请检查简体中文模式栏或弹窗，已停止匹配。')
                                break
                            if not self._wait_while_running(.5):
                                break
                        continue
                    if mode_attempts:
                        print(f'大厅模式：已确认{MODE_LABELS[target]}。')
                    mode_attempts = mode_waits = 0
                    if not f_start:
                        if not self._wait_while_running(.5):
                            break
                        continue
                if not f_start and not matched_from_lobby:
                    if not self._wait_while_running(.5):
                        break
                    continue
                f_count4, c_count4 = False, 0.
                if not f_start and not (f_load and self._match_requested):
                    f_count4, c_count4, _ = self.find_image(game_img, 'count4')
                now = time.strftime("%H:%M:%S")

                if not f_start and (f_count4 or (f_load and self._match_requested)):
                    if match_attempts:
                        match_attempts = 0
                        watchdog_timer = time.monotonic()
                    self.damage_gate.begin()

                if f_start:
                    if match_attempts >= self.MAX_MATCH_ATTEMPTS:
                        print(f'匹配已尝试 {match_attempts} 次，仍停留在大厅。请检查游戏提示和客户区尺寸；停止当前任务。')
                        break
                    if not self._ground_input_allowed():
                        continue
                    if not self._lobby_side_tasks(game_img, window_info, now):
                        # 轮换选图可能超过五分钟；确认开局设置完成是有效进展，下一帧再复核开始按钮。
                        if getattr(self, '_prestart_done', False):
                            watchdog_timer = time.monotonic()
                        continue
                    if not self._confirm_match_button(pos_start, lobby_state):
                        continue
                    if self.match_log is not None:
                        self.match_log.begin('发起匹配')
                    self._match_requested = True
                    matched_from_lobby = True
                    match_attempts += 1
                    print(f"[{now}] 大厅开始按钮已复核（{c_start:.2f}），匹配 {match_attempts}/{self.MAX_MATCH_ATTEMPTS}")
                    self.has_marked_this_match = False
                    self.is_waiting_for_jump = False
                    self.best_jump_point_coords = None
                    self.initial_target_coords = None
                    self.mid_game_counter = 0

                    if not self._wait_while_running(5.0):
                        break

                elif f_load:
                    print(f"[{now}] ⏳ 画面加载中...", end="\r", flush=True)
                    time.sleep(humanize.lognormal_delay(3.0, 0.12, 2.5, 3.6))

                elif not self.has_marked_this_match:
                    if not self.find_image(game_img, 'naozhong')[0]:
                        self._ground_press('m')
                        if not self._wait_while_running(1.5):
                            break
                        continue

                    mx, my = window_info['map_offset']
                    map_img = map_view(game_img, window_info)[my:my + self.MAP_SIZE, mx:mx + self.MAP_SIZE]
                    flight_path = self.extract_flight_path_v2(map_img)

                    if flight_path is None and not f_count4:
                        self.mid_game_counter += 1
                        print(f"[{now}] ⏳ 未提取到航线与倒计时，防误判确认中 ({self.mid_game_counter}/4)...", end="\r",
                              flush=True)
                        if self.mid_game_counter >= 4:
                            self.mid_game_counter = 0
                            self._ground_press('m')
                            matched_from_lobby = False
                            print('未确认航线或倒计时，等待返回大厅，不接管地面。')
                        else:
                            time.sleep(humanize.lognormal_delay(2.0, 0.15, 1.6, 2.5))
                        continue
                    else:
                        self.mid_game_counter = 0

                    if flight_path is not None:
                        match_attempts = 0
                        self.damage_gate.begin()
                        print(f"\n[{now}] 已确认地图航段：{tuple(map(round, flight_path.start))} 至 {tuple(map(round, flight_path.end))}")
                        if self.smart_mark(flight_path, window_info) and self.running:
                            self.has_marked_this_match = True
                            print("\n🛬 跳伞落地完毕，主引擎正式启动地面突击！")
                            self.start_auto_run(window_info)
                            matched_from_lobby = self._match_requested = False
                            self._prestart_done = self._daily_done_this_match = False
                            lobby_state = None

                        # 跳伞和地面阶段同步运行；中断返回也不应被算作主循环卡死。
                        watchdog_timer = time.monotonic()
                    else:
                        print(f"[{now}] ⏳ 倒计时识别中 (得分:{c_count4:.2f})，航线加载中，关闭地图等待刷新...")
                        self._human_key_hold('m', humanize.hold_time(0.07, 0.11, 0.2))
                        time.sleep(humanize.lognormal_delay(3.0, 0.15, 2.4, 3.8))

        except KeyboardInterrupt:
            print('任务收到键盘中断。')
        finally:
            print('全自动任务收尾，安全释放按键。')
            self.request_stop()
            # 🛡️ 新增：解除安全锁，恢复桌面！
            print("🛡️ 释放安全锁：正在恢复桌面图标...")
            self.toggle_desktop_icons(show=True)

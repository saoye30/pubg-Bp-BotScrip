# pubg2/core/mixins.py
import os
import time
import math
import random
import cv2
import numpy as np
import psutil
from PIL import ImageGrab
import win32gui
import win32con
import win32api
import pydirectinput
from config import Config
from core.camera import camera_steps, play_motion
from core.display import client_area, content_rect, find_pubg_window, map_to_virtual, match_hud_template, normalize_frame, screen_point
from core.flight import detect_flight_segment
from core.aim import HumanAim
from core import humanize, keybinds


class WindowMixin:
    """处理Windows窗口与屏幕截图的底层组件"""

    find_pubg_window = staticmethod(find_pubg_window)

    def bring_pubg_to_front(self):
        """恢复 PUBG 窗口并请求前台焦点，不跨线程附加输入队列。"""
        hwnd = self.find_pubg_window()
        self.pubg_hwnd = hwnd
        if not hwnd:
            print("暂未找到 PUBG 窗口，可能正在加载或窗口已关闭。")
            return False

        try:
            if not win32gui.IsWindow(hwnd):
                return False
            if win32gui.GetForegroundWindow() == hwnd and not win32gui.IsIconic(hwnd):
                self._focus_warning_hwnd = None
                return True

            # 只恢复最小化窗口；SW_RESTORE 不会像 TOPMOST 方案那样改变全局置顶状态。
            if win32gui.IsIconic(hwnd):
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
                time.sleep(.12)

            # Windows 前台锁可能拒绝后台线程抢焦点。直接请求并核验结果，
            # 不调用 AttachThreadInput（在不同完整性级别/桌面下会触发拒绝访问）。
            for attempt in range(3):
                try:
                    win32gui.BringWindowToTop(hwnd)
                except Exception:
                    pass
                try:
                    win32gui.SetForegroundWindow(hwnd)
                except Exception:
                    pass
                time.sleep(.06 if attempt < 2 else .02)
                if win32gui.GetForegroundWindow() == hwnd:
                    self._focus_warning_hwnd = None
                    return True

            if getattr(self, '_focus_warning_hwnd', None) != hwnd:
                print('⚠️ Windows 暂未允许 PUBG 获取前台焦点。请手动单击游戏窗口后再继续；未启用强制置顶。')
                self._focus_warning_hwnd = hwnd
            return False
        except Exception as exc:
            if getattr(self, '_focus_warning_hwnd', None) != hwnd:
                print(f'⚠️ 恢复 PUBG 窗口失败：{exc}')
                self._focus_warning_hwnd = hwnd
            return False

    def _capture_status(self, message):
        if message != getattr(self, '_capture_message', ''):
            print(f'画面检测：{message or "客户区已恢复正常"}')
            self._capture_message = message

    def capture_game_screen(self):
        try:
            hwnd = self.pubg_hwnd
            area = client_area(hwnd)
            shot = ImageGrab.grab(bbox=area.bbox, all_screens=not area.primary)
            if shot is None or shot.size != area.size:
                raise ValueError('截图尺寸与游戏客户区不一致，已跳过本帧')
            rgb = np.asarray(shot)
            rect = content_rect(rgb)
            x, y, w, h = rect
            # 先缩放再转色，避免为 2K/4K 画面额外分配整幅 BGR 缓冲区。
            frame = cv2.cvtColor(normalize_frame(rgb[y:y+h, x:x+w]), cv2.COLOR_RGB2BGR)
            if hwnd != self.pubg_hwnd or client_area(hwnd) != area:
                raise ValueError('截图期间窗口位置或尺寸改变，已跳过本帧')
            self._capture_status('')
            return frame, area.window_info(self.MAP_SIZE, rect)
        except (OSError, ValueError, win32gui.error, cv2.error) as exc:
            self._capture_status(str(exc))
            return None, None

    def _get_desktop_handles(self):
        """内部方法：精确获取桌面相关的所有底层窗口句柄"""
        import win32gui
        hwnd_progman = win32gui.FindWindow("Progman", "Program Manager")

        # 1. 正常情况
        hwnd_shelldll = win32gui.FindWindowEx(hwnd_progman, 0, "SHELLDLL_DefView", None)
        if hwnd_shelldll:
            hwnd_lv = win32gui.FindWindowEx(hwnd_shelldll, 0, "SysListView32", None)
            return hwnd_lv, hwnd_progman, hwnd_shelldll

        # 2. 幽灵窗口情况 (如使用了动态壁纸)
        hwnd_workerw = 0
        while True:
            hwnd_workerw = win32gui.FindWindowEx(0, hwnd_workerw, "WorkerW", None)
            if not hwnd_workerw:
                break
            hwnd_shelldll = win32gui.FindWindowEx(hwnd_workerw, 0, "SHELLDLL_DefView", None)
            if hwnd_shelldll:
                hwnd_lv = win32gui.FindWindowEx(hwnd_shelldll, 0, "SysListView32", None)
                return hwnd_lv, hwnd_progman, hwnd_shelldll

        return 0, 0, 0

    def toggle_desktop_icons(self, show=True):
        """
        🛡️ 防误触装甲：双重打击机制动态显示/隐藏桌面图标
        """
        import win32gui
        import win32con
        import time
        try:
            hwnd_lv, hwnd_progman, hwnd_shelldll = self._get_desktop_handles()
            if not hwnd_lv:
                return

            # 判断当前状态
            is_visible = win32gui.IsWindowVisible(hwnd_lv)
            if bool(is_visible) == bool(show):
                return  # 状态一致，不需要做任何操作

            # ⚔️ 第一击：常规发送
            win32gui.SendMessage(hwnd_progman, win32con.WM_COMMAND, 0x7402, 0)
            time.sleep(0.3)

            # ⚔️ 第二击：如果被拦截，强攻底层模块
            if bool(win32gui.IsWindowVisible(hwnd_lv)) != bool(show):
                win32gui.SendMessage(hwnd_shelldll, win32con.WM_COMMAND, 0x7402, 0)
                time.sleep(0.3)

        except Exception as e:
            print(f"⚠️ 切换桌面图标状态失败: {e}")

class VisionMixin:
    """处理OpenCV与底层识图的组件"""

    def _load_img(self, filename):
        # OpenCV 的 Windows 文件接口在含中文目录/文件名时可能返回空图。
        path = os.path.join(getattr(self, 'image_dir', Config.IMAGE_DIR), filename)
        try:
            data = np.fromfile(path, dtype=np.uint8)
            return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        except (OSError, cv2.error):
            return None

    def _map_labels(self, screen, threshold):
        """旧闹钟未命中时，同时核对地图图例和战绩栏，不靠单个通用词判断开图。"""
        if not hasattr(self, '_map_label_templates'):
            from core.task_plan import REFERENCE
            folder = REFERENCE / 'client_files' / 'images'
            self._map_label_templates = []
            for name in ('特殊空投补给箱', '淘汰', '助攻'):
                image = self._load_img(folder / f'地图打开-{name}.png')
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image is not None else None
                # 常量模板在 TM_CCOEFF_NORMED 下会处处满分。
                self._map_label_templates.append(gray if gray is not None and np.ptp(gray) else None)
        legend, *stats = self._map_label_templates
        if legend is None or not any(t is not None for t in stats):
            return False, 0., None
        gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)

        def match(template):
            if template is None or any(a > b for a, b in zip(template.shape, gray.shape)):
                return 0., None
            scores = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            return score, (x + template.shape[1] // 2, y + template.shape[0] // 2)

        score, center = match(legend)
        if score >= threshold:
            for stat in stats:
                other, _ = match(stat)
                if other >= threshold:
                    return True, min(score, other), center
        return False, 0., None

    def loading_visible(self, screen, info):
        template = getattr(self, 'loading_template', None)
        if template is None or screen is None or info is None:
            return False
        try:
            gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
            threshold = getattr(self, 'thresholds', {}).get('loading', .8)
            return match_hud_template(screen, info, gray, (1500, 820, 1920, 1080),
                                      max(.68, threshold - .10)) is not None
        except (cv2.error, TypeError, ValueError):
            return False

    def find_image(self, screen, template_name, custom_thresh=None):
        result = self._find_primary_image(screen, template_name, custom_thresh)
        if (template_name == 'naozhong' and not result[0] and screen is not None
                and screen.size and screen.ndim == 3 and screen.shape[2] in (3, 4)
                and screen.dtype == np.uint8):
            fallback = self._map_labels(screen, max(.90, custom_thresh or 0.))
            if fallback[0]:
                return fallback
        return result

    def _find_primary_image(self, screen, template_name, custom_thresh):
        # 动态懒加载新增的 confirm2.png
        if template_name == 'confirm2' and not hasattr(self, 'confirm2_template'):
            self.confirm2_template = self._load_img('confirm2.png')

        templates = {
            'start_btn': getattr(self, 'start_btn_template', None),
            'loading': getattr(self, 'loading_template', None),
            'count4': getattr(self, 'count4_template', None),
            'target': getattr(self, 'target_template', None),
            'naozhong': getattr(self, 'naozhong_template', None),
            'leave_game': getattr(self, 'leave_game_template', None),
            'password': getattr(self, 'password_template', None),
            'err': getattr(self, 'err_template', None),
            'back': getattr(self, 'back_template', None),
            'next': getattr(self, 'next_template', None),
            'confirm': getattr(self, 'confirm_template', None),
            'confirm2': getattr(self, 'confirm2_template', None),
            'close': getattr(self, 'close_template', None),
            'cancel': getattr(self, 'cancel_template', None)
            }
        template = templates.get(template_name)
        if screen is None or template is None: return False, 0.0, None

        try:
            result = cv2.matchTemplate(screen, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)

            # 🌟 核心逻辑：如果有临时传入的阈值就用传入的，否则用字典配置的，最后默认 0.8
            if custom_thresh is not None:
                thresh = custom_thresh
            elif hasattr(self, 'thresholds'):
                thresh = self.thresholds.get(template_name, 0.8)
            else:
                thresh = 0.8

            if max_val > 0.2:
                if template_name in ['count4', 'naozhong', 'start_btn', 'password']:
                    print(f"   🔍 识图监控: {template_name} 得分:{max_val:.4f} (当前设定阈值:{thresh:.2f})",
                            end="\r", flush=True)
            if max_val >= thresh:
                h, w = template.shape[:2]
                if template_name in ['count4', 'back', 'confirm', 'confirm2', 'password']:
                    print(f"\n   🎯 精准命中目标: {template_name} (得分:{max_val:.4f})")
                return True, float(max_val), (int(max_loc[0] + w // 2), int(max_loc[1] + h // 2))
            return False, float(max_val), None
        except Exception:
            return False, 0.0, None

    def find_image_in_map(self, map_img, template_name, custom_thresh=None):
        template = getattr(self, f'{template_name}_template', None)
        thresh = custom_thresh if custom_thresh else self.thresholds.get(template_name, 0.7)
        if map_img is None or template is None: return False, 0.0, None
        try:
            h, w = template.shape[:2]
            result = cv2.matchTemplate(map_img, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)
            if max_val >= thresh:
                return True, float(max_val), (int(max_loc[0] + w // 2), int(max_loc[1] + h // 2))
            return False, float(max_val), None
        except Exception:
            return False, 0.0, None

    def find_user_on_map(self, map_img):
        if map_img is None: return False, None, 0.0, None

        # 1. 尝试常规识图 (快速匹配)
        found, conf, pos = self.find_image_in_map(map_img, 'user', 0.6)
        if found: return True, pos, conf, 'template'

        # 2. 🌟 既然识图不稳，直接提取你图片中的“黄色圆圈”或“中心白点”
        try:
            hsv = cv2.cvtColor(map_img, cv2.COLOR_BGR2HSV)

            # 针对你图片中的黄色圆圈 (队友/自身高亮色)
            lower_yellow = np.array([20, 100, 100])
            upper_yellow = np.array([30, 255, 255])
            mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                # 严格限制面积，只找圆圈大小的物体，过滤掉地图大面积黄色块
                if 50 < area < 400:
                    x, y, w, h = cv2.boundingRect(cnt)
                    # 比例校验：User图标接近正方形
                    if 0.8 < (w / h) < 1.2:
                        cx, cy = x + w // 2, y + h // 2
                        return True, (cx, cy), 0.9, 'color_logic'
        except Exception:
            pass

        return False, None, 0.0, None

    def extract_flight_path_v2(self, map_img):
        return detect_flight_segment(map_img)

    def find_target_on_compass(self, game_img):
        if game_img is None: return None
        h, w = game_img.shape[:2]
        start_x, end_x = int(w * 0.25), int(w * 0.75)
        roi = game_img[0:int(h * 0.038), start_x:end_x]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([20, 150, 150]), np.array([35, 255, 255]))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > 5:
                M = cv2.moments(largest)
                if M['m00'] > 0: return int(M['m10'] / M['m00']) + start_x
        return None


class MathMixin:
    """处理坐标转换与几何测算的组件"""
    def transform_coordinates(self, ref_x, ref_y):
        scale_x = self.MAP_SIZE / self.ref_width
        scale_y = self.MAP_SIZE / self.ref_height
        return int(ref_x * scale_x), int(ref_y * scale_y)

    def find_best_target(self, flight_path):
        if not flight_path or not self.target_points:
            return None, None, float('inf')
        limit = min(100., self.jump_distance_threshold)
        candidates = []
        for target in self.target_points:
            coords = self.transform_coordinates(target['x'], target['y'])
            distance = flight_path.distance(*coords)
            candidates.append((target, coords, distance))

        # 可达点先看优先级、再看航段距离；全部超出范围时仍返回最近的点。
        def rank(candidate):
            point, _, distance = candidate
            if distance <= limit:
                return (0, -point.get('priority', 0), distance)
            return (1, 0, distance)

        choice = min(candidates, key=rank)
        print(f"   ✅ 测距完毕，选择跳伞区域: {choice[0]['name']} (航段距离={choice[2]:.1f}px)")
        return choice

    def convert_to_screen(self, map_coords, window_info):
        if window_info is None or map_coords is None: return None, None
        off_x, off_y = window_info['map_offset']
        point = map_to_virtual(window_info, off_x + map_coords[0], off_y + map_coords[1])
        return screen_point(window_info, *point)

    def virtual_to_real_screen(self, virtual_x, virtual_y, window_info):
        return screen_point(window_info, virtual_x, virtual_y)

    def get_next_dense_target(self):
        if hasattr(self, 'current_target_id'):
            self.target_points = [t for t in self.target_points if t['id'] != self.current_target_id]
        if not self.target_points: return None
        curr_x, curr_y = self.initial_target_coords
        best_target = None
        max_neighbors = -1
        min_dist_to_us = float('inf')
        neighbor_radius = 250.0
        for t in self.target_points:
            t_map_x, t_map_y = self.transform_coordinates(t['x'], t['y'])
            dist_from_us = math.sqrt((t_map_x - curr_x) ** 2 + (t_map_y - curr_y) ** 2)
            neighbors = 0
            for other_t in self.target_points:
                if other_t['id'] != t['id']:
                    o_map_x, o_map_y = self.transform_coordinates(other_t['x'], other_t['y'])
                    if math.sqrt((o_map_x - t_map_x) ** 2 + (o_map_y - t_map_y) ** 2) <= neighbor_radius:
                        neighbors += 1
            if neighbors > max_neighbors:
                max_neighbors = neighbors
                min_dist_to_us = dist_from_us
                best_target = t
            elif neighbors == max_neighbors:
                if dist_from_us < min_dist_to_us:
                    min_dist_to_us = dist_from_us
                    best_target = t
        return best_target


class ActionMixin:
    """处理键鼠执行与原子动作的组件"""

    # ------------------------------------------------------------------
    # 键位绑定 + 真人化输入原语：按住时长 / 鼠标轨迹 / 点击节奏（始终生效）
    # ------------------------------------------------------------------
    def bind_key(self, key):
        """按当前键位表解析实际键名；未配置时原样返回。"""
        return keybinds.resolve(key, getattr(self, 'keybinds', None))

    def human_key_tap(self, key):
        """按下→人体时长保持→松开。"""
        key = self.bind_key(key)
        ok_down = pydirectinput.keyDown(key, _pause=False)
        try:
            time.sleep(humanize.hold_time())
        finally:
            ok_up = pydirectinput.keyUp(key, _pause=False)
        return ok_down, ok_up

    def human_key_hold(self, key, duration=None):
        """按住一个键一段随机时长，用于地图/冲刺等需要持续按住的按键。"""
        key = self.bind_key(key)
        hold = duration if duration is not None else humanize.hold_time(0.06, 0.1, 0.2)
        ok_down = pydirectinput.keyDown(key, _pause=False)
        try:
            time.sleep(hold)
        finally:
            ok_up = pydirectinput.keyUp(key, _pause=False)
        return ok_down, ok_up

    def human_move_cursor(self, x, y):
        """沿贝塞尔曲线把光标送到 (x, y)，带过冲与回正。"""
        try:
            x0, y0 = win32gui.GetCursorPos()
        except Exception:
            x0, y0 = x, y
        path = humanize.cursor_path(x0, y0, int(x), int(y))
        return humanize.play_cursor_path(path, lambda px, py: win32api.SetCursorPos((px, py)),
                                         cancelled=self._input_cancelled)

    def _input_cancelled(self):
        return getattr(self, '_monitor_focus', False) and not self._ground_input_allowed()

    def human_click(self, x=None, y=None, *, clicks=1, button='left', move=True,
                    interval=None):
        """移动（可选）→ 随机按住 → 松开；支持双击与连点。"""
        if move and x is not None and y is not None:
            if self.human_move_cursor(x, y) is False:
                return False
        down = win32con.MOUSEEVENTF_LEFTDOWN if button == 'left' else win32con.MOUSEEVENTF_RIGHTDOWN
        up = win32con.MOUSEEVENTF_LEFTUP if button == 'left' else win32con.MOUSEEVENTF_RIGHTUP
        for i in range(clicks):
            if i:
                gap = interval if interval is not None else humanize.lognormal_delay(0.16, 0.3, 0.08, 0.4)
                time.sleep(gap)
            if self._input_cancelled():
                return False
            win32api.mouse_event(down, 0, 0, 0, 0)
            try:
                time.sleep(humanize.click_hold())
            finally:
                win32api.mouse_event(up, 0, 0, 0, 0)

    def human_pause(self, median, sigma=0.3, low=0.0, high=None):
        time.sleep(humanize.lognormal_delay(median, sigma, low, high))

    def _wait_while_running(self, seconds):
        """分段等待，停止后不再执行后续动作；暂停期间不消耗等待时间。"""
        while self.running and (self.is_paused or seconds > 0):
            if self.is_paused:
                time.sleep(0.1)
                continue
            step = min(0.1, seconds)
            time.sleep(step)
            seconds -= step
        return self.running

    def _launch_or_wait_for_pubg(self, *, window_only=False):
        """靶场冷启动只等待游戏窗口，不在大厅发送按键或开始地面操作。"""
        if not self._wait_while_running(0.2):
            return False
        running = any((proc.info['name'] or '').lower() == 'tslgame.exe'
                      for proc in psutil.process_iter(['name']))
        if not self._wait_while_running(0):
            return False
        if running:
            print('检测到 PUBG 进程，等待现有窗口，不重复启动。')
        else:
            try:
                os.startfile('steam://rungameid/578080')
            except OSError as exc:
                print(f'无法调用 Steam 启动 PUBG，请检查 Steam 客户端和协议关联：{exc}')
                return False
            print('已向 Steam 发送 PUBG 启动请求，等待 TslGame.exe 游戏窗口。')

        # 循环 75 次，每次休息 2 秒，最多 150 秒
        for i in range(75):
            if not self._wait_while_running(2):
                return False

            # 尝试把游戏拉到前台，如果成功说明窗口已经创建出来了
            if self.bring_pubg_to_front():
                session = getattr(self, 'game_session', None)
                if session is not None and not window_only:
                    session.attach(self.pubg_hwnd)
                # 靶场和已有游戏由各自的主循环检查弹窗，不在此处猜测界面。
                if running or window_only:
                    return self.running
                frame, info = self.capture_game_screen()
                if frame is not None and info is not None:
                    if self.close_activity_popup(frame, info):
                        continue
                    if self.mode_vision.detect(frame, info) or any(
                            self.find_image(frame, name)[0] or (name == 'loading' and self.loading_visible(frame, info)) for name in ('password', 'start_btn', 'loading')):
                        print('游戏画面已就绪。')
                        return self.running
            print(f'游戏仍在加载中 (已等待 {i * 2 + 2}/150 秒)', end="\r")

        print('150 秒内未确认 PUBG 窗口就绪，请检查 Steam 登录、更新和启动提示。未关闭游戏。')
        return False

    def handle_password_input(self, game_img, window_info):
        """
        处理房间/匹配密码输入逻辑
        :return: 如果成功触发了密码输入返回 True，否则返回 False
        """
        # 1. 寻找密码框标志
        found_pw, conf_pw, pos_pw = self.find_image(game_img, 'password')

        if found_pw:
            password = getattr(self, 'secondary_password', '')
            if not password:
                print('未配置二级密码，请手动处理后重新启动任务。')
                self.request_stop()
                return True
            if not self._ground_input_allowed():
                return True
            print(f"\n🔒 识别到密码输入框 (置信度:{conf_pw:.2f})，准备输入密码...")

            # 将虚拟坐标转换为真实屏幕物理坐标
            screen_x, screen_y = self.virtual_to_real_screen(pos_pw[0], pos_pw[1], window_info)
            if screen_x is None: return False

            # 【动作 1】：把鼠标沿曲线移过去并点击，以获取输入框的焦点
            self.human_click(screen_x, screen_y)
            time.sleep(humanize.lognormal_delay(0.36, 0.25, 0.2, 0.6))  # 等待光标闪烁

            # 【动作 2】：模拟真人键盘输入密码（逐字随机按住时长 + 随机间隔 + 偶发停顿）
            for i, char in enumerate(password):
                if not self._ground_input_allowed():
                    return True
                pydirectinput.keyDown(char, _pause=False)
                try:
                    time.sleep(humanize.hold_time(0.045, 0.075, 0.14))
                finally:
                    pydirectinput.keyUp(char, _pause=False)
                if i < len(password) - 1:
                    # 偶尔在字符之间多想一下（8% 概率多停 0.2~0.45 秒）
                    pause = 0.25 if random.random() < 0.08 else 0.0
                    time.sleep(humanize.lognormal_delay(0.11, 0.3, 0.06, 0.24) + pause)
            time.sleep(humanize.lognormal_delay(0.45, 0.25, 0.25, 0.8))

            # 【动作 3】：重新截图，寻找“确认”按钮
            new_img, window_info = self.capture_game_screen()
            if new_img is not None and window_info is not None:
                # 🌟 优先寻找专属的 confirm2.png
                found_cf, conf_cf, pos_cf = self.find_image(new_img, 'confirm2')
                # 如果没找到，再找通用的 confirm.png
                if not found_cf:
                    found_cf, conf_cf, pos_cf = self.find_image(new_img, 'confirm')

                if found_cf:
                    print(f"✅ 找到确认按钮 (置信度:{conf_cf:.2f})，执行点击提交！")
                    cx, cy = self.virtual_to_real_screen(pos_cf[0], pos_cf[1], window_info)

                    time.sleep(humanize.react_time())
                    if not self._ground_input_allowed():
                        return True
                    self.human_click(cx, cy)

                    # 💡 强制等待3秒，让游戏加载并关闭弹窗，防止死循环
                    print("⏳ 等待密码验证与弹窗关闭...")
                    time.sleep(humanize.lognormal_delay(3.0, 0.12, 2.4, 3.8))
                    return True
                else:
                    print("⚠️ 屏幕上未发现【确认】按钮！等待下一次循环重试...")
                    time.sleep(humanize.lognormal_delay(1.0, 0.2, 0.7, 1.5))
                    return True
        return False

    def rotate_mouse_raw(self, dx, dy=0, *, duration=None, sway=True):
        def cancelled():
            return (self.is_paused or self.check_interrupt() or not self.pubg_hwnd
                    or win32gui.GetForegroundWindow() != self.pubg_hwnd)

        def send(x, y):
            win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, x, y, 0, 0)

        steps = camera_steps(dx, dy, step_ms=Config.CAMERA_STEP_MS,
                             scale=Config.CAMERA_DURATION_SCALE, duration=duration,
                             sway=Config.CAMERA_SWAY if sway else 0,
                             phase=time.perf_counter() * 2.4,
                             human=True, rng=random)
        return play_motion(steps, send, cancelled)

    def anti_afk_jiggle(self):
        """不对称的微小相对位移，打破引擎的输入死锁（幅度/方向/停留时长随机）"""
        amp = random.choice((1, 1, 2))
        sign = random.choice((-1, 1))
        win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, sign * amp, 0, 0, 0)
        time.sleep(humanize.lognormal_delay(0.014, 0.35, 0.006, 0.03))
        win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, -sign * amp, 0, 0, 0)

    def compass_align(self, window_info):
        """类人罗盘对准：反应延迟 + 限速分次修正 + 死区，不再每帧乘系数硬甩。"""
        cw = window_info['game_size'][0]
        center_x = cw // 2
        print("🧭 [动作] 罗盘定向校准中...")
        aim = HumanAim(gain=0.55, deadzone=14.0, max_step=120.0,
                       latency=(0.14, 0.28), tick=(0.11, 0.22))
        sweep = HumanAim(gain=1.0, deadzone=0.0, max_step=70.0,
                         latency=(0.2, 0.38), tick=(0.22, 0.42), noise=2.0)
        aligned = 0
        for _ in range(90):
            if self.check_interrupt(): return False
            img, _ = self.capture_game_screen()
            target_cx = self.find_target_on_compass(img) if img is not None else None
            now = time.monotonic()
            if target_cx is None:
                delta = sweep.update(80, now)
                if delta:
                    self.rotate_mouse_raw(delta, 0)
                aligned = 0
            else:
                diff = target_cx - center_x
                delta = aim.update(diff, now)
                if delta:
                    self.rotate_mouse_raw(delta, 0)
                if abs(diff) <= 14:
                    aligned += 1
                    if aligned >= 2:
                        print("🎯 罗盘锁定完毕！")
                        return True
                else:
                    aligned = 0
            time.sleep(humanize.lognormal_delay(0.04, 0.3, 0.02, 0.08))
        return False

    def stop_all_movement(self):
        self._release_ground_keys()

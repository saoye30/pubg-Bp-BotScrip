"""仅在已确认的 PUBG 二级密码弹窗中填写用户本次指定的数字。"""
from functools import cached_property

import cv2
import numpy as np

from core.display import match_hud_template
from core.strategy import validate_password


class PasswordDialog:
    """以标题为定位锚点。图像仅来自用户提供的空白验证界面，不保存游戏帧。"""
    def __init__(self, load):
        def gray(name):
            image = load(name)
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if isinstance(image, np.ndarray) else None

        self.title = gray('pin_title.png')
        self.empty = gray('pin_empty.png')
        self.confirm = gray('confirm2.png')
        strip = gray('pin_digits.png')
        self.keys = np.hsplit(strip, 10) if strip is not None and strip.shape == (24, 200) else ()

    def locate(self, frame, info):
        return match_hud_template(frame, info, self.title, (520, 100, 1400, 460), .86)

    @staticmethod
    def _score(patch, template):
        if template is None or any(a < b for a, b in zip(patch.shape, template.shape)):
            return -1.
        return float(cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED).max())

    def _keypad(self, panel):
        if not self.keys:
            return None
        positions = {}
        for row in range(2):
            for col in range(5):
                x, y = 60 + 66 * col, 180 + 66 * row
                tile = panel[y-17:y+17, x-15:x+15]
                scores = [self._score(tile, key) for key in self.keys]
                best, second = sorted(scores, reverse=True)[:2]
                digit = str(scores.index(best))
                if best < .84 or best - second < .045 or digit in positions:
                    return None
                positions[digit] = x, y
        return positions

    def _length(self, panel):
        # 只统计掩码符号，忽略输入框边界、清除按钮与细光标，不读取字段内容。
        field = panel[71:102, 68:348]
        _, _, stats, _ = cv2.connectedComponentsWithStats((field > 105).astype(np.uint8))
        marks = [w for x, y, w, h, area in stats[1:] if 3 <= w <= 18 and 3 <= h <= 22 and area >= 7]
        # 空框光标在占位文字模板左起第 7 列闪烁。匹配时跳过左端，掩码仍检查整个字段。
        if self.empty is not None and self._score(panel[68:106, 76:202], self.empty[:, 12:]) >= .85:
            return None if marks else 0
        return len(marks) or None

    @staticmethod
    def _panel(frame, anchor):
        cx, cy, width, height = anchor
        sx, sy = width / 300, height / 52
        left, right, bottom = round(cx - 230*sx), round(cx + 230*sx), round(cy + 490*sy)
        if left < 0 or right > frame.shape[1] or bottom > frame.shape[0]:
            return None
        return cv2.resize(cv2.cvtColor(frame[cy:bottom, left:right], cv2.COLOR_BGR2GRAY), (460, 490))

    def ready_state(self, frame, info):
        """无标题返回 None；弹窗未画全返回空元组；完整时仅比较布局和输入长度。"""
        anchor = self.locate(frame, info)
        if anchor is None:
            return None
        panel = self._panel(frame, anchor)
        if panel is None:
            return ()
        count = self._length(panel)
        keys = self._keypad(panel)
        if count is None or keys is None:
            return ()
        return anchor, count, keys

    def action(self, frame, info, count, digit=None):
        anchor = self.locate(frame, info)
        if anchor is None:
            return None
        panel = self._panel(frame, anchor)
        if panel is None:
            return None
        cx, cy, width, height = anchor
        sx, sy = width / 300, height / 52
        left = round(cx - 230*sx)
        if self._length(panel) != count:
            return None
        keys = self._keypad(panel)
        if keys is None:
            return None
        if digit is None:
            # 只提交当前弹窗中已亮起的专属按钮，绝不回退到通用“确认”。
            button = panel[418:482, 115:345]
            if not 6 <= count <= 8 or self._score(button, self.confirm) < .78 or button.mean() < 75:
                return None
            x, y = 230, 450
        else:
            x, y = keys[digit]
            # 在当前识别出的 60×60 键内点击，避开中心数字，移动后仍能复核完整键盘。
            x += 18
            y += 16
        return ('submit' if digit is None else 'key'), (round(left + x*sx), round(cy + y*sy))


class PasswordMixin:
    @cached_property
    def password_dialog(self):
        return PasswordDialog(self._load_img)

    def handle_password_input(self, game_img, window_info):
        dialog = self.password_dialog
        state = dialog.ready_state(game_img, window_info)
        if state is None:
            return False  # 验证是可选弹窗，不增加正常进大厅的等待时间。
        if not state:
            # 标题可能比键盘先绘制。丢弃该帧，既不点通用按钮也不触发暂停。
            self._wait_while_running(.5)
            return True

        def manual_verification(message):
            # 结束任务会触发游戏关闭和配置还原；验证不确定时只暂停，保留现场。
            with self._input_lock:
                if not self.running:
                    return True
                self.password_attempted = True
                if not self.is_paused:
                    self._pause_locked()
                self.pause_hint = '请在 PUBG 手动完成二级验证，进入大厅后按 HOME 继续。'
                print(f'二级密码：{message} 已暂停，不再自动填写。{self.pause_hint}')
            return True

        if not self._ground_input_allowed():
            return True
        generation = getattr(self, '_pause_generation', 0)
        hwnd = self.pubg_hwnd

        def active():
            return (generation == getattr(self, '_pause_generation', 0) and hwnd == self.pubg_hwnd
                    and self._ground_input_allowed())

        # 第一次完整出现后再等 3 秒。弹窗消失、窗口变化或布局不稳时交还主循环，
        # 不使用旧帧点大厅，也不消耗本次任务的填写机会。
        for _ in range(3):
            if not self._wait_while_running(1.) or not active():
                return True
            game_img, current = self.capture_game_screen()
            if game_img is None or current != window_info or dialog.ready_state(game_img, current) != state:
                return True
        if not active():
            return True

        if getattr(self, 'password_attempted', False):
            return manual_verification('仍需验证。')
        try:
            password = validate_password(getattr(self, 'secondary_password', ''))
        except ValueError:
            password = ''
        if not password:
            return manual_verification('未设置有效密码。')

        # 只允许一次用户指定的输入序列。部分成功、画面变化或验证失败都不重试。
        self.password_attempted = True
        frame = game_img
        for count, digit in enumerate((*password, None)):
            if not active():
                return True
            def resolve(image, info):
                return dialog.action(image, info, count, digit) if active() else None

            if count:
                # 网络或界面动画可能延迟更新，只重取画面，不补点上一个键。
                for _ in range(4):
                    if not self._wait_while_running(.22) or not active():
                        return True
                    frame, current = self.capture_game_screen()
                    if frame is None or current != window_info:
                        return manual_verification('窗口或画面已变化。')
                    action = resolve(frame, window_info)
                    if action:
                        break
            else:
                action = resolve(frame, window_info)
            if not action or not self._click_verified_action(action, window_info, resolve, direct=True):
                if not count:
                    return manual_verification('无法确认空白输入框或键盘。')
                return manual_verification('无法确认输入进度或确认按钮。')
        print('二级密码已提交一次，等待游戏验证。')
        self._wait_while_running(3.)
        return True

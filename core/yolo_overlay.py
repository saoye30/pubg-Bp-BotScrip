"""在游戏客户区上显示透明、鼠标穿透的 YOLO 调试框。"""
import time
import tkinter as tk

import win32con
import win32gui

FRAME_SIZE = (1920, 1080)
TRANSPARENT = "#010203"


def box_to_viewport(box, viewport):
    """把归一化 YOLO 框映射到实际客户区像素。"""
    x, y, width, height = viewport
    sx, sy = width / FRAME_SIZE[0], height / FRAME_SIZE[1]
    x1, y1, x2, y2, *_ = box
    return (round(x + x1 * sx), round(y + y1 * sy),
            round(x + x2 * sx), round(y + y2 * sy))


class YoloOverlay:
    """Tk 透明窗体只负责绘制；始终置顶但不激活且点击穿透。"""
    def __init__(self, master):
        self.window = tk.Toplevel(master)
        self.window.withdraw()
        self.window.overrideredirect(True)
        self.window.configure(bg=TRANSPARENT)
        self.window.wm_attributes("-topmost", True)
        self.window.wm_attributes("-transparentcolor", TRANSPARENT)
        self.canvas = tk.Canvas(self.window, bg=TRANSPARENT, bd=0, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.window.update_idletasks()
        self.hwnd = win32gui.GetParent(self.window.winfo_id()) or self.window.winfo_id()
        style = win32gui.GetWindowLong(self.hwnd, win32con.GWL_EXSTYLE)
        style |= (win32con.WS_EX_LAYERED | win32con.WS_EX_TRANSPARENT |
                  win32con.WS_EX_TOOLWINDOW | win32con.WS_EX_NOACTIVATE)
        win32gui.SetWindowLong(self.hwnd, win32con.GWL_EXSTYLE, style)
        self._expiry = None
        self._focus_poll = None
        self._generation = 0
        self._game_hwnd = None
        self._poll_focus()

    def _poll_focus(self):
        if not self.window.winfo_exists():
            return
        if self._game_hwnd and win32gui.GetForegroundWindow() != self._game_hwnd:
            self.hide()
        self._focus_poll = self.window.after(150, self._poll_focus)

    def hide(self):
        if self.window.winfo_exists():
            self.window.withdraw()
            self.canvas.delete("all")

    def update(self, boxes, info, game_hwnd, names=None):
        if not self.window.winfo_exists():
            return
        if not game_hwnd or win32gui.GetForegroundWindow() != game_hwnd:
            self.hide()
            return
        self._game_hwnd = game_hwnd
        sx, sy = info.get("screen_pos", (0, 0))
        ox, oy = info.get("content_offset", (0, 0))
        width, height = info.get("content_size") or info.get("real_client_size") or FRAME_SIZE
        x, y, width, height = sx + ox, sy + oy, int(width), int(height)
        self.window.geometry(f"{width}x{height}+{x}+{y}")
        self.canvas.configure(width=width, height=height)
        self.canvas.delete("all")
        viewport = (0, 0, width, height)
        for row in boxes:
            if len(row) < 6:
                continue
            x1, y1, x2, y2 = box_to_viewport(row, viewport)
            cls_id, confidence = int(row[5]), float(row[4])
            if cls_id == -1:
                color, name = "#42cfff", "人物"
            elif cls_id == 0:
                color, name = "#4df5ad", "厕所/建筑"
            elif cls_id == 1:
                color, name = "#ff6b78", "门"
            else:
                color = "#ffd166"
                if isinstance(names, dict):
                    name = str(names.get(cls_id, f"类别{cls_id}"))
                elif isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
                    name = str(names[cls_id])
                else:
                    name = f"类别{cls_id}"
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=3)
            self.canvas.create_text(x1 + 4, y1 + 3, anchor="nw", fill=color,
                                    font=("Consolas", 11, "bold"),
                                    text=f"{name} {confidence:.2f}")
        # 最后挖空交互提示区，避免框线截断 F 字形或遮住推门/关闭门文字。
        hud = box_to_viewport((1050, 590, 1280, 710), viewport)
        self.canvas.create_rectangle(*hud, outline="", fill=TRANSPARENT)
        self.window.deiconify()
        win32gui.SetWindowPos(self.hwnd, win32con.HWND_TOPMOST, x, y, width, height,
                              win32con.SWP_NOACTIVATE | win32con.SWP_SHOWWINDOW)
        self._generation += 1
        generation = self._generation
        if self._expiry is not None:
            try:
                self.window.after_cancel(self._expiry)
            except tk.TclError:
                pass
        self._expiry = self.window.after(450, self._expire, generation)

    def _expire(self, generation):
        if generation == self._generation:
            self.hide()
        self._expiry = None

    def destroy(self):
        if self.window.winfo_exists():
            for timer in (self._expiry, self._focus_poll):
                if timer is not None:
                    try:
                        self.window.after_cancel(timer)
                    except tk.TclError:
                        pass
            self.window.destroy()

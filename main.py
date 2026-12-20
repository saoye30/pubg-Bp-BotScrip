# -*- coding: utf-8 -*-
"""PUBG BP Bot 可视化启动控制台。

使用 Tkinter 实现，不额外依赖浏览器或前端构建工具；布局和视觉风格参考
D:\\alien-booster-auto-ad 的液态玻璃控制台：顶部状态条、模式卡片、系统面板和实时日志。
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import queue
import threading
import time
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

# DPI 感知：避免高分屏下卡片、按钮与截图坐标缩放不一致。
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).with_name(".yolo")))
os.environ.setdefault("YOLO_OFFLINE", "true")

from config import Config


class _QueueWriter:
    """将后台线程的 print 转成 UI 日志，不阻塞机器人主循环。"""

    def __init__(self, q: queue.Queue[str]):
        self.q = q

    def write(self, text: str) -> int:
        text = text.replace("\r", "")
        if text.strip():
            try:
                self.q.put_nowait(text.rstrip())
            except queue.Full:
                pass
        return len(text)

    def flush(self) -> None:
        pass


class DashboardApp:
    BG = "#080d16"
    PANEL = "#101a2a"
    PANEL_2 = "#132238"
    PANEL_3 = "#172944"
    LINE = "#263b59"
    TEXT = "#e7f0ff"
    MUTED = "#8fa5c4"
    BLUE = "#4ca7ff"
    CYAN = "#49d9e8"
    GREEN = "#42d392"
    AMBER = "#f6bd60"
    RED = "#ff6b78"

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("PUBG BP Bot · 控制中心")
        self.root.geometry(f"{min(root.winfo_screenwidth()-30, 1120)}x{min(root.winfo_screenheight()-85, 720)}")
        self.root.minsize(940, 590)
        root.tk.call("tk", "scaling", min(1.5, float(root.tk.call("tk", "scaling"))))
        self.root.configure(bg=self.BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.log_queue = queue.Queue(maxsize=600)
        self.events = queue.SimpleQueue()
        self.waiting = False
        self.stopping = False
        self.dark = True
        self.logs_count = 0
        self.controller: PUBGSmartMarkerV9 | None = None
        self.worker: threading.Thread | None = None
        self.started_at = 0.0
        self.closing = False

        self.status_var = tk.StringVar(value="准备中")
        self.status_detail_var = tk.StringVar(value="正在加载控制器与视觉资源")
        self.model_var = tk.StringVar(value="YOLO 模型 · 检测中")
        self.gpu_var = tk.StringVar(value="推理设备 · 检测中")
        self.window_var = tk.StringVar(value="游戏窗口 · 未连接")
        self.runtime_var = tk.StringVar(value="00:00:00")

        self._build_ui()
        self._set_status("准备中", "正在加载控制器与视觉资源", self.BLUE)
        self.root.after(80, self._drain_logs)
        self.root.after(500, self._refresh_runtime)
        self.toggle_theme()
        self._start_initialize()

    def _font(self, size: int, weight: str = "normal"):
        return ("Microsoft YaHei UI", size, weight)

    def _frame(self, parent, bg=None, **kw):
        return tk.Frame(parent, bg=bg or self.PANEL, highlightthickness=1,
                        highlightbackground=self.LINE, **kw)

    def _label(self, parent, text="", size=10, color=None, weight="normal", **kw):
        return tk.Label(parent, text=text, fg=color or self.TEXT, bg=parent.cget("bg"),
                        font=self._font(size, weight), **kw)

    def _button(self, parent, text, command, *, accent=False, danger=False, width=None):
        bg = self.RED if danger else (self.BLUE if accent else self.PANEL_3)
        fg = "#06101d" if accent else self.TEXT
        btn = tk.Button(parent, text=text, command=command, width=width,
                        font=self._font(10, "bold"), fg=fg, bg=bg,
                        activeforeground="#ffffff", activebackground=self.CYAN if accent else self.LINE,
                        relief="flat", bd=0, padx=16, pady=10, cursor="hand2",
                        disabledforeground="#5c6d86")
        return btn

    def _build_ui(self):
        # ---------- 顶部栏 ----------
        top = tk.Frame(self.root, bg=self.BG, height=72)
        top.pack(fill="x", padx=26, pady=(20, 10))
        top.pack_propagate(False)

        brand = tk.Frame(top, bg=self.BG)
        brand.pack(side="left", fill="y")
        tk.Label(brand, text="◈", fg=self.CYAN, bg=self.BG, font=self._font(28, "bold")).pack(side="left", padx=(0, 12))
        title_box = tk.Frame(brand, bg=self.BG)
        title_box.pack(side="left", fill="y")
        self._label(title_box, "PUBG BP BOT", 19, self.TEXT, "bold").pack(anchor="w")
        self._label(title_box, "智能挂机 · 视觉控制中心", 9, self.MUTED).pack(anchor="w", pady=(1, 0))

        status_box = tk.Frame(top, bg=self.PANEL_2, highlightthickness=1, highlightbackground=self.LINE)
        status_box.pack(side="right", fill="y", padx=(12, 0))
        self.status_dot = tk.Label(status_box, text="●", fg=self.BLUE, bg=self.PANEL_2, font=self._font(13, "bold"))
        self.status_dot.pack(side="left", padx=(14, 5))
        status_text = tk.Frame(status_box, bg=self.PANEL_2)
        status_text.pack(side="left", padx=(0, 16), pady=9)
        self.status_label = self._label(status_text, "准备中", 10, self.TEXT, "bold")
        self.status_label.pack(anchor="w")
        self._label(status_text, "运行状态", 8, self.MUTED).pack(anchor="w")

        self.theme_btn = self._button(top, "亮色玻璃", self.toggle_theme)
        self.theme_btn.pack(side="right", pady=12)
        self._label(top, textvariable=self.status_detail_var, size=9, color=self.MUTED).pack(side="right", padx=16)

        # ---------- 主布局 ----------
        body = tk.Frame(self.root, bg=self.BG)
        body.pack(fill="both", expand=True, padx=26, pady=(0, 16))
        body.grid_columnconfigure(0, weight=7, uniform="layout")
        body.grid_columnconfigure(1, weight=3, uniform="layout")
        body.grid_rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=self.BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.grid_rowconfigure(2, weight=1)
        left.grid_columnconfigure(0, weight=1)

        hero = self._frame(left, self.PANEL_2)
        hero.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        hero.grid_columnconfigure(0, weight=1)
        self._label(hero, "任务控制", 10, self.MUTED, "bold").grid(row=0, column=0, sticky="w", padx=20, pady=(17, 3))
        self._label(hero, "选择本次任务", 18, self.TEXT, "bold").grid(row=1, column=0, sticky="w", padx=20)
        self._label(hero, "全自动模式会启动游戏；靶场测试需先进入游戏并标记目标。", 9, self.MUTED).grid(row=2, column=0, sticky="w", padx=20, pady=(4, 15))

        modes = tk.Frame(hero, bg=self.PANEL_2)
        modes.grid(row=3, column=0, sticky="ew", padx=18, pady=(0, 18))
        modes.grid_columnconfigure(0, weight=1, uniform="mode")
        modes.grid_columnconfigure(1, weight=1, uniform="mode")
        self.auto_btn = self._mode_card(modes, 0, "01", "全自动挂机", "自动拉起游戏、匹配、跳伞和地面寻点", self.start_auto)
        self.test_btn = self._mode_card(modes, 1, "02", "靶场测试", "进入游戏后测试视角、识别和开门动作", self.start_test)

        controls = self._frame(left, self.PANEL)
        controls.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        controls.grid_columnconfigure(0, weight=1)
        self.mode_label = self._label(controls, "尚未选择运行模式", 10, self.MUTED, "bold")
        self.mode_label.grid(row=0, column=0, sticky="w", padx=18, pady=(14, 2))
        self._label(controls, "快捷键：HOME 暂停 / END 停止", 9, self.MUTED).grid(row=1, column=0, sticky="w", padx=18, pady=(0, 12))
        actions = tk.Frame(controls, bg=self.PANEL)
        actions.grid(row=0, column=1, rowspan=2, sticky="e", padx=14, pady=12)
        self.pause_btn = self._button(actions, "暂停", self.toggle_pause, width=9)
        self.pause_btn.pack(side="left", padx=4)
        self.stop_btn = self._button(actions, "停止", self.stop_run, danger=True, width=9)
        self.stop_btn.pack(side="left", padx=4)
        self.pause_btn.configure(state="disabled")
        self.stop_btn.configure(state="disabled")

        logs = self._frame(left, self.PANEL)
        logs.grid(row=2, column=0, sticky="nsew")
        logs.grid_rowconfigure(1, weight=1)
        logs.grid_columnconfigure(0, weight=1)
        self._label(logs, "运行日志", 10, self.MUTED, "bold").grid(row=0, column=0, sticky="w", padx=18, pady=(13, 8))
        self.clear_btn = self._button(logs, "清空", self.clear_logs)
        self.clear_btn.configure(pady=2, padx=10, font=self._font(9))
        self.clear_btn.grid(row=0, column=0, sticky="e", padx=12, pady=7)
        self.log_text = tk.Text(logs, width=1, height=2, bg="#09121f", fg="#b9cbe6", insertbackground=self.CYAN,
                                relief="flat", bd=0, wrap="word", font=("Consolas", 9),
                                padx=14, pady=10, state="disabled")
        self.log_text.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))

        # ---------- 右侧状态 ----------
        right = tk.Frame(body, bg=self.BG)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        self._label(right, "系统概览", 10, self.MUTED, "bold").grid(row=0, column=0, sticky="w", pady=(0, 8))
        self._stat_card(right, 1, "模型状态", self.model_var, "◇", self.BLUE)
        self._stat_card(right, 2, "推理设备", self.gpu_var, "✦", self.CYAN)
        self._stat_card(right, 3, "游戏窗口", self.window_var, "▣", self.GREEN)
        self._stat_card(right, 4, "运行时长", self.runtime_var, "◷", self.AMBER)

        tip = self._frame(right, self.PANEL_2)
        tip.grid(row=5, column=0, sticky="ew", pady=(10, 0))
        self._label(tip, "使用提示", 10, self.TEXT, "bold").pack(anchor="w", padx=16, pady=(15, 8))
        for text in ("• 首次启动会预热 YOLO 模型", "• 靶场测试请先进入游戏", "• HOME 可随时暂停机器人"):
            self._label(tip, text, 9, self.MUTED).pack(anchor="w", padx=16, pady=3)
        tk.Frame(tip, bg=self.PANEL_2, height=8).pack()

        self._set_buttons(False)

    def _mode_card(self, parent, column, code, title, detail, command):
        card = tk.Frame(parent, bg=self.PANEL, highlightthickness=1, highlightbackground=self.LINE, cursor="hand2")
        card.grid(row=0, column=column, sticky="ew", padx=5)
        card.grid_columnconfigure(1, weight=1)
        tk.Label(card, text=code, fg=self.CYAN, bg=self.PANEL, font=self._font(18, "bold")).grid(row=0, column=0, rowspan=2, padx=(10, 7), pady=14)
        tk.Label(card, text=title, fg=self.TEXT, bg=self.PANEL, font=self._font(10, "bold")).grid(row=0, column=1, sticky="w", pady=(13, 2))
        tk.Label(card, text=detail, fg=self.MUTED, bg=self.PANEL, font=self._font(8), wraplength=138, justify="left").grid(row=1, column=1, sticky="w", pady=(0, 13))
        btn = tk.Button(card, text="启动", command=command, fg="#06101d", bg=self.BLUE,
                        activebackground=self.CYAN, relief="flat", bd=0, font=self._font(9, "bold"), cursor="hand2")
        btn.grid(row=0, column=2, rowspan=2, padx=9, ipadx=7, ipady=4)
        return btn

    def _stat_card(self, parent, row, title, value_var, icon, color):
        card = self._frame(parent, self.PANEL)
        card.grid(row=row, column=0, sticky="ew", pady=4)
        tk.Label(card, text=icon, fg=color, bg=self.PANEL, font=self._font(19, "bold")).pack(side="left", padx=(14, 11), pady=12)
        body = tk.Frame(card, bg=self.PANEL)
        body.pack(side="left", fill="x", expand=True, pady=10)
        self._label(body, title, 8, self.MUTED, "bold").pack(anchor="w")
        self._label(body, size=10, weight="bold", textvariable=value_var, wraplength=205,
                    justify="left").pack(anchor="w", pady=(2, 0))

    def clear_logs(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def toggle_theme(self):
        # 同一套组件使用亮色和暗色两套配色，切换时不重建任务或日志。
        names = "BG PANEL PANEL_2 PANEL_3 LINE TEXT MUTED BLUE CYAN GREEN AMBER RED".split()
        light = "#e8eef6 #ffffff #f5f9ff #e0ecfc #cfdbeb #15243a #536881 #1767c8 #006a94 #18794e #a35d00 #c62828".split()
        target = light if self.dark else [getattr(type(self), k) for k in names]
        palette = {getattr(self, k): v for k, v in zip(names, target)}
        palette.update({"#09121f": "#f4f8fe", "#b9cbe6": "#314662", "#06101d": "#ffffff"}
                       if self.dark else {"#f4f8fe": "#09121f", "#314662": "#b9cbe6"})
        def recolor(w):
            for key in ("background", "foreground", "highlightbackground", "activebackground", "insertbackground"):
                if key in w.keys() and w.cget(key) in palette:
                    w.configure(**{key: palette[w.cget(key)]})
            for child in w.winfo_children():
                recolor(child)
        recolor(self.root)
        for k, v in zip(names, target):
            setattr(self, k, v)
        self.dark = not self.dark
        for btn in (self.auto_btn, self.test_btn, self.stop_btn):
            btn.configure(fg="#06101d" if self.dark else "#ffffff", disabledforeground="#aec4df" if not self.dark else "#284260")
        self.theme_btn.configure(text="亮色玻璃" if self.dark else "曜石暗镜")

    def _set_status(self, title, detail, color):
        self.status_var.set(title)
        self.status_detail_var.set(detail)
        self.status_label.configure(text=title)
        self.status_dot.configure(fg=color)

    def _set_buttons(self, enabled: bool):
        state = "normal" if enabled else "disabled"
        self.auto_btn.configure(state=state)
        self.test_btn.configure(state=state)

    def _start_initialize(self):
        self._append_log("正在初始化视觉控制器…")
        self.worker = threading.Thread(target=self._initialize_worker, daemon=True)
        self.worker.start()

    def _initialize_worker(self):
        out = _QueueWriter(self.log_queue)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                import pyautogui
                from logic.bot import PUBGSmartMarkerV9
                pyautogui.FAILSAFE = False
                self.controller = PUBGSmartMarkerV9()
                self.controller.init_yolo()
            model = Path(Config.MODEL_PATH)
            self.events.put(lambda: self.model_var.set(f"YOLO 模型 · {'已加载' if model.exists() else '路径异常'}"))
            try:
                import torch
                gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            except Exception:
                gpu = "CPU"
            self.events.put(lambda: self.gpu_var.set(gpu.replace("NVIDIA GeForce ", "")))
            self.events.put(self._ready)
        except Exception:
            error = traceback.format_exc()
            self.log_queue.put(error)
            self.events.put(lambda: self._set_status("初始化失败", "请检查日志后重新启动", self.RED))

    def _ready(self):
        if self.closing:
            return
        self._set_buttons(True)
        self._set_status("已就绪", "选择一个运行模式开始", self.GREEN)
        self._append_log("控制器已就绪，可以开始运行。")

    def _append_log(self, text: str):
        self.log_text.configure(state="normal")
        stamp = time.strftime("%H:%M:%S")
        self.log_text.insert("end", f"[{stamp}] {text}\n")
        self.logs_count += 1
        if self.logs_count % 40 == 0 and int(self.log_text.index("end-1c").split(".")[0]) > 600:
            self.log_text.delete("1.0", "101.0")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _drain_logs(self):
        try:
            for _ in range(40):
                self._append_log(self.log_queue.get_nowait())
        except queue.Empty:
            pass
        while not self.events.empty():
            self.events.get_nowait()()
        if not self.closing:
            self.root.after(80, self._drain_logs)

    def _refresh_runtime(self):
        if self.started_at:
            seconds = max(0, int(time.time() - self.started_at))
            self.runtime_var.set(time.strftime("%H:%M:%S", time.gmtime(seconds)))
        hwnd = ctypes.windll.user32.FindWindowW(None, "PUBG：绝地求生 ")
        self.window_var.set("已检测到游戏" if hwnd else "未检测到游戏")
        if self.started_at and self.controller and not self.stopping:
            if not self.controller.running:
                self.stop_run()
            else:
                paused = self.controller.is_paused
                self.pause_btn.configure(text="继续" if paused else "暂停")
                title = "已暂停" if paused else ("等待 F8" if self.waiting else "运行中")
                self._set_status(title, self.mode_label.cget("text"), self.AMBER if paused else self.CYAN)
        if not self.closing:
            self.root.after(500, self._refresh_runtime)

    def _launch_worker(self, title, target):
        if not self.controller or (self.worker and self.worker.is_alive()):
            return
        self.stopping = False
        self.waiting = False
        self.runtime_var.set("00:00:00")
        self.controller.running = True
        self.controller.is_paused = False
        self.started_at = time.time()
        self.mode_label.configure(text=title)
        self._set_status("运行中", title, self.CYAN)
        self.pause_btn.configure(state="normal", text="暂停")
        self.stop_btn.configure(state="normal")
        self._set_buttons(False)
        out = _QueueWriter(self.log_queue)

        def run_target():
            failed = False
            import keyboard
            hook = None
            def end():
                self.controller.request_stop()
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    hook = keyboard.add_hotkey("end", end)
                    target()
            except Exception:
                failed = True
                out.write(traceback.format_exc())
            finally:
                if hook:
                    with contextlib.suppress(Exception):
                        keyboard.remove_hotkey(hook)
                self.controller.request_stop()
                if title == "全自动挂机":
                    with contextlib.suppress(Exception):
                        self.controller.toggle_desktop_icons(show=True)
                if not self.closing:
                    self.events.put(lambda: self._run_finished(failed))

        self.worker = threading.Thread(target=run_target, daemon=True)
        self.worker.start()

    def start_auto(self):
        self._launch_worker("全自动挂机", self.controller.run)

    def start_test(self):
        def target():
            if not self.controller.bring_pubg_to_front():
                raise RuntimeError("找不到 PUBG 窗口，请先启动游戏。")
            self.log_queue.put("已切回游戏，请按 F8 激活靶场测试。")
            import keyboard
            self.waiting = True
            while self.controller.running:
                if not self.controller.is_paused and keyboard.is_pressed("f8"):
                    self.waiting = False
                    if self.controller.bring_pubg_to_front() and self.controller.running:
                        self.controller.start_auto_run()
                    break
                time.sleep(0.04)
        self._launch_worker("靶场测试", target)

    def toggle_pause(self):
        if self.controller:
            self.controller.toggle_pause()
            paused = self.controller.is_paused
            self.pause_btn.configure(text="继续" if paused else "暂停")
            self._set_status("已暂停" if paused else "运行中", "HOME 可切换状态", self.AMBER if paused else self.CYAN)

    def stop_run(self):
        self.stopping = True
        self.pause_btn.configure(state="disabled")
        self.stop_btn.configure(state="disabled")
        if self.controller:
            self.controller.request_stop()
            self._set_status("正在停止", "等待当前动作安全释放", self.AMBER)

    def _run_finished(self, failed=False):
        self.started_at = 0
        self.pause_btn.configure(state="disabled", text="暂停")
        self.stop_btn.configure(state="disabled")
        self._set_buttons(bool(self.controller))
        if not self.closing:
            if failed:
                self._set_status("任务失败", "请查看下方日志", self.RED)
            else:
                self._set_status("已停止", "可以再次选择运行模式", self.MUTED)
            self.mode_label.configure(text="尚未选择运行模式")

    def close(self):
        if self.closing:
            return
        self.closing = True
        if self.started_at:
            self.stop_run()
        self._set_buttons(False)
        self._finish_close()

    def _finish_close(self):
        if self.worker and self.worker.is_alive():
            self._set_status("正在退出", "正在等待当前任务结束", self.AMBER)
            self.root.after(100, self._finish_close)
            return
        if self.controller:
            with contextlib.suppress(Exception):
                import keyboard
                keyboard.unhook_all()
            self.controller._endgame_pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    root = tk.Tk()
    try:
        DashboardApp(root)
        root.mainloop()
    except Exception:
        messagebox.showerror("启动失败", traceback.format_exc())
        root.destroy()


if __name__ == "__main__":
    main()

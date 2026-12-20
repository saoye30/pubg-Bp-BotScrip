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
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from logic.bot import PUBGSmartMarkerV9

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
        self.stopping = False
        self.dark = True
        self.logs_count = 0
        self.controller: PUBGSmartMarkerV9 | None = None
        self.worker: threading.Thread | None = None
        self.started_at = 0.0
        self.closing = False
        self._keybinds_window = None
        self._keybinds_vars = {}

        self.status_var = tk.StringVar(value="准备中")
        self.status_detail_var = tk.StringVar(value="正在加载控制器与视觉资源")
        self.model_var = tk.StringVar(value="YOLO 模型 · 检测中")
        self.gpu_var = tk.StringVar(value="推理设备 · 检测中")
        self.window_var = tk.StringVar(value="游戏窗口 · 未连接")
        self.runtime_var = tk.StringVar(value="00:00:00")
        self.observe_var = tk.BooleanVar(value=True)
        self.solo_var = tk.BooleanVar(value=True)
        self.cue_var = tk.StringVar(value='')
        self._last_cue_log = 0.0
        self.damage_var = tk.StringVar(value="—  /  —  /  —  /  —  /  —")
        self.damage_hint = tk.StringVar(value="每 5 局至少 1 局有伤害 · ? 未识别")

        self._build_ui()
        self._set_status("准备中", "正在加载控制器与视觉资源", self.BLUE)
        self.root.after(80, self._drain_logs)
        self.root.after(500, self._refresh_runtime)
        self.toggle_theme()
        self._f8_down = False
        self._start_initialize()
        self.root.after(40, self._poll_f8)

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
        top.pack(fill="x", padx=26, pady=(10, 8))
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
        self._label(hero, "选择本次任务", 14, self.TEXT, "bold").grid(row=1, column=0, sticky="w", padx=20, pady=(8, 0))
        self._label(hero, "靶场：F8 直接启动，再按停止。全自动挂机请点左侧启动。", 9, self.MUTED).grid(row=2, column=0, sticky="w", padx=20, pady=(1, 7))

        modes = tk.Frame(hero, bg=self.PANEL_2)
        modes.grid(row=3, column=0, sticky="ew", padx=12, pady=(0, 10))
        modes.grid_columnconfigure(0, weight=1, uniform="mode")
        modes.grid_columnconfigure(1, weight=1, uniform="mode")
        self.auto_btn = self._mode_card(modes, 0, "01", "全自动挂机", "自动拉起游戏、匹配、跳伞和地面寻点", self.start_auto)
        self.test_btn = self._mode_card(modes, 1, "02", "靶场测试", "F8 启停，测试识别和开门", self.start_test)

        controls = self._frame(left, self.PANEL)
        controls.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        controls.grid_columnconfigure(0, weight=1)
        self.mode_label = self._label(controls, "尚未选择运行模式", 10, self.MUTED, "bold")
        self.mode_label.grid(row=0, column=0, sticky="w", padx=18, pady=(14, 2))
        self._label(controls, "F8 启停靶场 · HOME 暂停/继续", 9, self.MUTED, wraplength=260, justify="left").grid(row=1, column=0, sticky="w", padx=18, pady=(0, 12))
        actions = tk.Frame(controls, bg=self.PANEL)
        actions.grid(row=0, column=1, rowspan=2, sticky="e", padx=8, pady=8)
        self.keys_btn = self._button(actions, "键位设置", self.open_keybinds)
        self.keys_btn.pack(side="left", padx=4)
        self.pause_btn = self._button(actions, "暂停", self.toggle_pause)
        self.pause_btn.pack(side="left", padx=4)
        self.stop_btn = self._button(actions, "停止 · F8", self.stop_run, danger=True)
        self.stop_btn.pack(side="left", padx=4)
        for button in (self.keys_btn, self.pause_btn, self.stop_btn):
            button.configure(padx=10, font=self._font(9, 'bold'))
        self.pause_btn.configure(state="disabled")
        self.stop_btn.configure(state="disabled")

        logs = self._frame(left, self.PANEL)
        logs.grid(row=2, column=0, sticky="nsew")
        logs.grid_rowconfigure(2, weight=1)
        logs.grid_columnconfigure(0, weight=1)
        heading = tk.Frame(logs, bg=self.PANEL)
        heading.grid(row=0, column=0, sticky="ew", padx=(14, 78), pady=8)
        self._label(heading, "运行日志", 10, self.MUTED, "bold").pack(side="left")
        self.observe_btn = tk.Checkbutton(heading, text="声画提示", variable=self.observe_var,
                                          font=self._font(9), bg=self.PANEL, fg=self.TEXT,
                                          activebackground=self.PANEL, selectcolor=self.PANEL_3,
                                          activeforeground=self.TEXT, command=self._refresh_cue)
        self.observe_btn.pack(side="left", padx=8)
        self.solo_btn = tk.Checkbutton(heading, text="单排自动拾枪/开火", variable=self.solo_var,
                                       font=self._font(9), bg=self.PANEL, fg=self.TEXT,
                                       activebackground=self.PANEL, selectcolor=self.PANEL_3,
                                       activeforeground=self.TEXT)
        self.solo_btn.pack(side="left", padx=(0, 6))
        self.cue_label = self._label(logs, textvariable=self.cue_var, size=9, color=self.CYAN,
                                     wraplength=500, justify="left")
        self.clear_btn = self._button(logs, "清空", self.clear_logs)
        self.clear_btn.configure(pady=2, padx=10, font=self._font(9))
        self.clear_btn.grid(row=0, column=0, sticky="e", padx=12, pady=7)
        self.log_text = tk.Text(logs, width=1, height=2, bg="#09121f", fg="#b9cbe6", insertbackground=self.CYAN,
                                relief="flat", bd=0, wrap="word", font=("Consolas", 9),
                                padx=14, pady=5, state="disabled")
        self.log_text.grid(row=2, column=0, sticky="nsew", padx=10, pady=(0, 10))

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
        self._label(tip, "本组伤害 · 按对局顺序", 10, self.TEXT, "bold").pack(anchor="w", padx=14, pady=(10, 3))
        self._label(tip, textvariable=self.damage_var, size=10, color=self.CYAN, weight="bold").pack(anchor="w", padx=14)
        self._label(tip, textvariable=self.damage_hint, size=9, color=self.MUTED).pack(anchor="w", padx=14, pady=3)
        self.review_btn = self._button(tip, "复核结算 · 4 秒后读取", self.review_damage)
        self.review_btn.configure(pady=5)
        self.review_btn.pack(fill="x", padx=14, pady=(2, 8))

        self._set_buttons(False)

    def _mode_card(self, parent, column, code, title, detail, command):
        card = tk.Frame(parent, bg=self.PANEL, highlightthickness=1, highlightbackground=self.LINE, cursor="hand2")
        card.grid(row=0, column=column, sticky="ew", padx=5)
        card.grid_columnconfigure(1, weight=1)
        tk.Label(card, text=code, fg=self.CYAN, bg=self.PANEL, font=self._font(18, "bold")).grid(row=0, column=0, rowspan=2, padx=(10, 7), pady=14)
        tk.Label(card, text=title, fg=self.TEXT, bg=self.PANEL, font=self._font(10, "bold")).grid(row=0, column=1, sticky="w", pady=(7, 2))
        tk.Label(card, text=detail, fg=self.MUTED, bg=self.PANEL, font=self._font(8), wraplength=138, justify="left").grid(row=1, column=1, sticky="w", pady=(0, 7))
        btn = tk.Button(card, text="启动", command=command, fg="#06101d", bg=self.BLUE,
                        activebackground=self.CYAN, relief="flat", bd=0, font=self._font(9, "bold"), cursor="hand2")
        btn.grid(row=0, column=2, rowspan=2, padx=9, ipadx=7, ipady=4)
        return btn

    def _stat_card(self, parent, row, title, value_var, icon, color):
        card = self._frame(parent, self.PANEL)
        card.grid(row=row, column=0, sticky="ew", pady=4)
        tk.Label(card, text=icon, fg=color, bg=self.PANEL, font=self._font(19, "bold")).pack(side="left", padx=(14, 11), pady=6)
        body = tk.Frame(card, bg=self.PANEL)
        body.pack(side="left", fill="x", expand=True, pady=5)
        self._label(body, title, 8, self.MUTED, "bold").pack(anchor="w")
        self._label(body, size=10, weight="bold", textvariable=value_var, wraplength=205,
                    justify="left").pack(anchor="w", pady=(2, 0))

    # ------------------------------------------------------------------
    # 键位设置窗口
    # ------------------------------------------------------------------
    def _keybinds_current(self):
        from core import keybinds
        if self.controller is not None and getattr(self.controller, 'keybinds', None):
            return dict(self.controller.keybinds)
        return keybinds.load()

    def open_keybinds(self):
        from core import keybinds
        if self._keybinds_window is not None and self._keybinds_window.winfo_exists():
            self._keybinds_window.lift()
            self._keybinds_window.focus_force()
            return
        current = self._keybinds_current()
        win = tk.Toplevel(self.root)
        self._keybinds_window = win
        self._keybinds_vars = {}
        win.title("键位设置 · PUBG BP Bot")
        win.configure(bg=self.BG)
        win.resizable(False, False)
        win.transient(self.root)
        win.protocol("WM_DELETE_WINDOW", self._close_keybinds)

        header = tk.Frame(win, bg=self.BG)
        header.pack(fill="x", padx=22, pady=(18, 4))
        tk.Label(header, text="游戏键位设置", fg=self.TEXT, bg=self.BG,
                 font=self._font(15, "bold")).pack(anchor="w")
        tk.Label(header, text="按你在游戏里的实际键位填写；逻辑动作 → 实体键。保存后立即生效并写入 keybinds.json。",
                 fg=self.MUTED, bg=self.BG, font=self._font(9),
                 wraplength=560, justify="left").pack(anchor="w", pady=(3, 0))

        grid = tk.Frame(win, bg=self.PANEL, highlightthickness=1, highlightbackground=self.LINE)
        grid.pack(fill="both", expand=True, padx=22, pady=10)
        per_col = (len(keybinds.ACTIONS) + 1) // 2
        for i, (name, label, default) in enumerate(keybinds.ACTIONS):
            col = (i // per_col) * 2
            row = i % per_col
            tk.Label(grid, text=label, fg=self.TEXT, bg=self.PANEL,
                     font=self._font(9)).grid(row=row, column=col, sticky="w", padx=(16, 6), pady=6)
            var = tk.StringVar(value=current.get(name, default))
            self._keybinds_vars[name] = var
            entry = tk.Entry(grid, textvariable=var, width=10, fg=self.CYAN, bg=self.PANEL_3,
                             insertbackground=self.CYAN, relief="flat", justify="center",
                             font=("Consolas", 10, "bold"), highlightthickness=1,
                             highlightbackground=self.LINE, highlightcolor=self.BLUE)
            entry.grid(row=row, column=col + 1, sticky="w", padx=(0, 10), ipady=3)
            entry.bind("<Return>", lambda _e: self.save_keybinds())

        self._keybinds_hint = tk.Label(
            win, fg=self.MUTED, bg=self.BG, font=self._font(8), justify="left", wraplength=560,
            text="可填键名：w a s d shift ctrl space tab esc enter delete f1~f12 up down left right 等；不区分大小写。")
        self._keybinds_hint.pack(anchor="w", padx=24, pady=(0, 2))
        self._keybinds_status = tk.Label(win, text="", fg=self.MUTED, bg=self.BG, font=self._font(9, "bold"))
        self._keybinds_status.pack(anchor="w", padx=24, pady=(0, 6))

        footer = tk.Frame(win, bg=self.BG)
        footer.pack(fill="x", padx=22, pady=(4, 18))
        tk.Button(footer, text="恢复默认", command=self._reset_keybinds_entries, fg=self.TEXT,
                  bg=self.PANEL_3, activebackground=self.LINE, activeforeground="#ffffff",
                  relief="flat", bd=0, padx=14, pady=9, cursor="hand2",
                  font=self._font(10, "bold")).pack(side="left")
        self._keybinds_close_btn = tk.Button(
            footer, text="关闭", command=self._close_keybinds, fg=self.TEXT, bg=self.PANEL_3,
            activebackground=self.LINE, activeforeground="#ffffff", relief="flat", bd=0,
            padx=14, pady=9, cursor="hand2", font=self._font(10, "bold"))
        self._keybinds_close_btn.pack(side="right")
        self._keybinds_save_btn = tk.Button(
            footer, text="保存并应用", command=self.save_keybinds, fg="#06101d", bg=self.BLUE,
            activebackground=self.CYAN, relief="flat", bd=0, padx=16, pady=9, cursor="hand2",
            font=self._font(10, "bold"))
        self._keybinds_save_btn.pack(side="right", padx=(0, 8))

        win.update_idletasks()
        x = self.root.winfo_rootx() + max(0, (self.root.winfo_width() - win.winfo_width()) // 2)
        y = self.root.winfo_rooty() + max(0, (self.root.winfo_height() - win.winfo_height()) // 2)
        win.geometry(f"+{x}+{y}")

    def _close_keybinds(self):
        if self._keybinds_window is not None and self._keybinds_window.winfo_exists():
            self._keybinds_window.destroy()
        self._keybinds_window = None
        self._keybinds_vars = {}

    def _reset_keybinds_entries(self):
        from core import keybinds
        for name, _label, default in keybinds.ACTIONS:
            var = self._keybinds_vars.get(name)
            if var is not None:
                var.set(default)
        if hasattr(self, '_keybinds_status'):
            self._keybinds_status.configure(text="已填回默认键位，点击「保存并应用」后生效。", fg=self.AMBER)

    def save_keybinds(self):
        from core import keybinds
        raw = {}
        for name, _label, _default in keybinds.ACTIONS:
            var = self._keybinds_vars.get(name)
            raw[name] = var.get() if var is not None else ''
        try:
            if self.controller is None:
                clean = keybinds.save(raw)
            else:
                clean = self.controller.apply_keybinds(raw, persist=True)
        except Exception as exc:
            if hasattr(self, '_keybinds_status'):
                self._keybinds_status.configure(text=f"保存失败：{exc}", fg=self.RED)
            return False
        for name, key in clean.items():
            if name in self._keybinds_vars:
                self._keybinds_vars[name].set(key)
        if hasattr(self, '_keybinds_status'):
            self._keybinds_status.configure(text=f"已保存并应用 → {keybinds.path()}", fg=self.GREEN)
        self._append_log("键位设置已保存并立即生效。")
        return True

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
            for key in ("background", "foreground", "highlightbackground", "activebackground", "insertbackground", "selectcolor", "activeforeground"):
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
        blocked = self.controller is not None and self.controller.damage_gate.state.blocked
        self.observe_btn.configure(state=state)
        self.solo_btn.configure(state=state)
        self.auto_btn.configure(state="disabled" if blocked else state)
        self.review_btn.configure(state=state)
        self.test_btn.configure(state=state)

    def _refresh_damage(self):
        if self.controller is None:
            return False
        state = self.controller.damage_gate.state
        self.damage_var.set(state.summary)
        if state.blocked:
            self.damage_hint.set("已锁定 · 手动打出伤害后复核结算")
        elif any(state.rounds):
            self.damage_hint.set("本组已达标 · ? 未识别 · … 进行中")
        else:
            self.damage_hint.set("每 5 局至少 1 局有伤害 · ? 未识别")
        return state.blocked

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
        if self._refresh_damage():
            self._set_status("匹配已锁定", "请复核有伤害的结算页", self.AMBER)
            self._append_log("上组 5 局未确认伤害，自动匹配已锁定。")
            return
        self._set_status("已就绪", "按 F8 启动靶场，或选择运行模式", self.GREEN)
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

    def _refresh_cue(self):
        text = ''
        if self.observe_var.get():
            bot = self.controller
            observer = getattr(bot, 'observer', None)
            if not self.started_at or bot is None:
                text = '地面阶段读取游戏声音 · 仅作提示'
            elif self.stopping or not bot.running or bot.is_paused:
                text = '观察已停止'
            elif not bot.observe_enabled:
                text = '本任务不采集声音'
            elif bot.observe_error:
                text = bot.observe_error
            elif observer is not None:
                text = observer.status()
                if '同侧' in text and time.monotonic() - self._last_cue_log >= 3:
                    self._last_cue_log = time.monotonic()
                    self._append_log(f'声画提示：{text}')
            else:
                text = '等待地面阶段'
        if text and not self.cue_var.get():
            self.cue_label.grid(row=1, column=0, sticky="w", padx=14, pady=(0, 4))
        elif not text and self.cue_var.get():
            self.cue_label.grid_remove()
        self.cue_var.set(text)

    def _refresh_runtime(self):
        self._refresh_cue()
        self._refresh_damage()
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
                title = "已暂停" if paused else "运行中"
                self._set_status(title, self.mode_label.cget("text"), self.AMBER if paused else self.CYAN)
        if not self.closing:
            self.root.after(500, self._refresh_runtime)

    def _launch_worker(self, title, target):
        if self.closing or self.started_at or not self.controller or (self.worker and self.worker.is_alive()):
            return
        self.stopping = False
        self.runtime_var.set("00:00:00")
        try:
            from core import keybinds
            self.controller.apply_keybinds(keybinds.load())
        except Exception as exc:
            self._append_log(f"键位应用失败，已取消启动：{exc}")
            self._set_status("启动失败", "请检查按键释放状态和键位设置", self.RED)
            return
        self.controller.observe_enabled = self.observe_var.get() and title in ("全自动挂机", "靶场测试")
        self.controller.solo_enabled = self.solo_var.get() and title in ("全自动挂机", "靶场测试")
        self.controller.observe_error = ''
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
            import win32con
            # 用键状态轮询代替全局键盘钩子；每秒扫几次，足够及时响应 END
            watch = threading.Event()

            def watch_end():
                while not watch.is_set():
                    try:
                        if ctypes.windll.user32.GetAsyncKeyState(win32con.VK_END) & 0x8000:
                            self.controller.request_stop()
                            return
                    except Exception:
                        return
                    time.sleep(0.05)

            watcher = threading.Thread(target=watch_end, daemon=True)
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    watcher.start()
                    target()
            except Exception:
                failed = True
                out.write(traceback.format_exc())
            finally:
                watch.set()
                self.controller.request_stop()
                if title == "全自动挂机":
                    with contextlib.suppress(Exception):
                        self.controller.toggle_desktop_icons(show=True)
                if not self.closing:
                    self.events.put(lambda: self._run_finished(failed))

        self.worker = threading.Thread(target=run_target, daemon=True)
        self.worker.start()

    def review_damage(self):
        self._launch_worker("复核结算", self.controller.review_damage)

    def start_auto(self):
        self._launch_worker("全自动挂机", self.controller.run)

    def _poll_f8(self):
        # Tk 主线程处理按下沿：按住不重复触发，初始化和收尾期间不能启动新任务。
        if self.closing:
            return
        self.root.after(40, self._poll_f8)
        user32 = ctypes.windll.user32
        down = bool(user32.GetAsyncKeyState(0x77) & 0x8000)
        pressed, self._f8_down = down and not self._f8_down, down
        if not pressed:
            return
        if self.started_at:
            if not self.stopping:
                self.stop_run()
            return
        if self.test_btn.cget('state') != 'normal' or self._keybinds_window is not None:
            return
        hwnd = user32.FindWindowW(None, "PUBG：绝地求生 ")
        if hwnd and (user32.GetForegroundWindow() == hwnd or self.root.focus_displayof() is not None):
            self.start_test()
        else:
            self._append_log('F8 未启动：请先切到训练场，再按 F8。')

    def start_test(self):
        def target():
            if not self.controller.running:
                return
            if not self.controller.bring_pubg_to_front():
                raise RuntimeError("找不到 PUBG 窗口，请先启动游戏。")
            if self.controller.running:
                self.controller.start_auto_run(training=True)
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
            blocked = self._refresh_damage()
            if failed:
                self._set_status("任务失败", "请查看下方日志", self.RED)
            elif blocked:
                self._set_status("匹配已锁定", "请复核有伤害的结算页", self.AMBER)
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
                self.controller._hotkey_stop.set()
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

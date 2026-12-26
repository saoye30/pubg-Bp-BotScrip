# -*- coding: utf-8 -*-
"""PUBG BP Bot 可视化启动控制台。

使用 Tkinter 实现，不额外依赖浏览器或前端构建工具；布局和视觉风格参考
D:\\alien-booster-auto-ad 的液态玻璃控制台：顶部状态条、模式卡片、系统面板和实时日志。
"""
from __future__ import annotations

import contextlib
import ctypes
from dataclasses import replace
from datetime import datetime, timedelta
import os
import queue
import sys
import threading
import time
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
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
from core.display import describe_window, find_pubg_window
from core.yolo_overlay import YoloOverlay
from core.manual_backup import ManualBackup
from core.match_log import MatchLog
from core.pubg_settings import (DISPLAY_DESCRIPTION, FIXED_DESCRIPTION, AutoGameSession,
                                GameExitCancelled, GameExitRequiredError, ProfileRecoveryError,
                                describe_settings, game_running, locate_settings, read_values as read_pubg_values)
from core.strategy import (CIRCLE_ENTRY_MODE_OPTIONS, CIRCLE_TARGET_MODE_OPTIONS,
                            DAMAGE_MODE_OPTIONS, PERSPECTIVE_OPTIONS, TEAM_PLAY_MODE_OPTIONS,
                            TRAINING_AREAS, StrategySettings,
                            load_strategy, save_strategy, validate_password)
from core.task_plan import (BEIJING, MAP_CODES, POINT_LABELS, TaskPlan, apply_profile,
                            load_plan, preview, profiles, read_points, save_plan)


class _QueueWriter:
    """后台输出先写入当前对局文件，再投递到有容量上限的 UI 队列。"""

    def __init__(self, q: queue.Queue[str], match_log: MatchLog | None = None):
        self.q = q
        self.match_log = match_log

    def write(self, text: str) -> int:
        text = text.replace("\r", "")
        if text.strip():
            if self.match_log is not None:
                self.match_log.write(text)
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
        self._pending_restores: dict[Path, AutoGameSession] = {}
        self._plan_window = None
        self._stats_window = None
        self._settings_window = None
        self._previous_tick = self._stop_deadline = None
        self._auto_running = False
        self.plan_hint = tk.StringVar()
        try:
            self.plan, self.points = load_plan()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.plan, self.points = TaskPlan(), []
            self.log_queue.put(f'任务配置读取失败，定时已关闭，请重新载入点位：{exc}')
        if not self.points:
            self.log_queue.put('未找到有效的地图点位；自动寻点不可用，请检查地图点库。')
        self._update_plan_hint()

        self.status_var = tk.StringVar(value="准备中")
        self.status_detail_var = tk.StringVar(value="正在加载控制器与视觉资源")
        self.model_var = tk.StringVar(value="YOLO 模型 · 检测中")
        self.gpu_var = tk.StringVar(value="推理设备 · 检测中")
        self.window_var = tk.StringVar(value="游戏窗口 · 未连接")
        self.runtime_var = tk.StringVar(value="00:00:00")
        self.run_mode_var = tk.StringVar(value="auto")
        self.home_mode_title = tk.StringVar(value="全自动挂机")
        self.observe_var = tk.BooleanVar(value=True)
        self.solo_var = tk.BooleanVar(value=True)
        self.yolo_overlay_var = tk.BooleanVar(value=False)
        self.yolo_overlay = None
        self._last_overlay_post = 0.0
        self.cue_var = tk.StringVar(value='')
        self._last_cue_log = 0.0
        self.damage_var = tk.StringVar(value="BP —    ·    伤害 —")
        # 任务计划是已保存地图的唯一来源；两个页面共用一份待保存的选择。
        self._bp_map = tk.StringVar(value=self.plan.map_name)
        self.strategy = replace(load_strategy(), map_name=self._bp_map.get())
        self.password_var = tk.StringVar(value=self.strategy.secondary_password)
        self.home_mode_detail = tk.StringVar(value=self._auto_mode_detail())
        self.details_context = tk.StringVar(value="细节设置 · 全自动挂机")
        self._detail_vars = {}
        self._detail_status = None

        self._build_ui()
        self._set_status("准备中", "正在加载控制器与视觉资源", self.BLUE)
        self.root.after(80, self._drain_logs)
        self.root.after(500, self._refresh_runtime)
        self.toggle_theme()
        self._f8_down = self._f10_down = False
        self._start_initialize()
        self.root.after(40, self._poll_hotkeys)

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

    def _nav_button(self, parent, text, command, *, icon, compact=False):
        from PIL import Image, ImageDraw, ImageTk

        # 高分辨率绘制后缩小，避免图标依赖系统符号字体。
        tile = Image.new('RGBA', (80, 80))
        draw = ImageDraw.Draw(tile)
        if icon == 'archive':
            draw.rounded_rectangle((0, 0, 79, 79), radius=19, fill='#b45309')
            draw.rounded_rectangle((17, 19, 62, 30), radius=4, fill='white')
            draw.rounded_rectangle((21, 34, 58, 59), radius=5, fill='white')
            draw.rounded_rectangle((32, 39, 47, 43), radius=2, fill='#b45309')
        elif icon == 'dashboard':
            draw.rounded_rectangle((0, 0, 79, 79), radius=19, fill='#2563eb')
            for x in (18, 43):
                for y in (18, 43):
                    draw.rounded_rectangle((x, y, x + 18, y + 18), radius=4, fill='white')
        else:
            raise ValueError(f'未定义的跳转图标：{icon}')

        size = round(parent.winfo_fpixels('15p'))
        btn = self._button(parent, text, command)
        btn.image = ImageTk.PhotoImage(tile.resize((size, size), Image.Resampling.LANCZOS), master=btn)
        btn.configure(image=btn.image, compound='left', padx=10, pady=5 if compact else 10,
                      activeforeground=self.TEXT, activebackground=self.LINE, takefocus=True)
        btn.bind('<Enter>', lambda _: btn.configure(bg=self.LINE))
        btn.bind('<Leave>', lambda _: btn.configure(bg=self.PANEL_3))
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

        # 独立于日志和运行状态，初始化结束、切换标签时也不会被覆盖。
        self.startup_notice = self._label(self.root, size=9, color=self.AMBER, weight='bold',
                                          anchor='w', padx=14, pady=8, wraplength=820, justify='left',
                                          highlightthickness=1, highlightbackground=self.AMBER)
        self.startup_notice.configure(bg=self.PANEL_2)
        self._recovery_path = None
        notice = self.recovery_banner = tk.Frame(self.root, bg=self.PANEL_2, highlightthickness=1,
                                                 highlightbackground=self.AMBER)
        self.recovery_button = self._nav_button(notice, '处理备份', self._open_recovery_settings,
                                                icon='archive', compact=True)
        self.recovery_button.pack(side='right', padx=8, pady=4)
        self.recovery_label = self._label(notice, size=9, color=self.AMBER, weight='bold',
                                          wraplength=705, justify='left')
        self.recovery_label.pack(side='left', padx=14, pady=5)

        # ---------- 主内容：所有功能在同一窗口分页，不再层层弹窗 ----------
        style = ttk.Style(self.root)
        # Use a theme whose notebook tab trough follows the configured palette;
        # native Windows themes otherwise leave a dark strip to the right of tabs.
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Main.TNotebook", background=self.BG, fieldbackground=self.BG,
                        borderwidth=0, tabmargins=(0, 0, 0, 0), lightcolor=self.BG,
                        darkcolor=self.BG, bordercolor=self.BG)
        style.configure("Main.TNotebook.Tab", background=self.PANEL_2, foreground=self.MUTED,
                        padding=(16, 9), font=self._font(9, "bold"))
        style.map("Main.TNotebook.Tab", background=[("selected", self.BLUE)],
                  foreground=[("selected", "#06101d")])
        body = self.main_tabs = ttk.Notebook(self.root, style="Main.TNotebook")
        body.pack(fill="both", expand=True, padx=24, pady=(0, 14))
        home = self.home_page = tk.Frame(body, bg=self.BG)
        self.plan_page = tk.Frame(body, bg=self.BG)
        self.details_page = tk.Frame(body, bg=self.BG)
        self.stats_page = tk.Frame(body, bg=self.BG)
        self.settings_page = tk.Frame(body, bg=self.BG)
        for page, title in ((home, "控制台"), (self.plan_page, "任务计划"),
                            (self.details_page, "细节设置"), (self.stats_page, "数据总览"),
                            (self.settings_page, "设置 / 环境 / PUBG 配置")):
            body.add(page, text=title)
        # Tabs can be opened directly; build their content on first selection too.
        body.bind("<<NotebookTabChanged>>", self._on_main_tab_changed)
        home.grid_columnconfigure(0, weight=7, uniform="layout")
        home.grid_columnconfigure(1, weight=3, uniform="layout")
        home.grid_rowconfigure(0, weight=1)

        left = tk.Frame(home, bg=self.BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.grid_rowconfigure(2, weight=1)
        left.grid_columnconfigure(0, weight=1)

        hero = self._frame(left, self.PANEL_2)
        hero.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        hero.grid_columnconfigure(0, weight=1)
        hero_head = tk.Frame(hero, bg=self.PANEL_2)
        hero_head.grid(row=0, column=0, columnspan=2, sticky="ew", padx=18, pady=(12, 8))
        hero_head.columnconfigure(0, weight=1)
        title_group = tk.Frame(hero_head, bg=self.PANEL_2)
        title_group.grid(row=0, column=0, sticky="w")
        self._label(title_group, "本次任务", 14, self.TEXT, "bold").pack(anchor="w")
        self._label(title_group, textvariable=self.plan_hint, size=9, color=self.MUTED, wraplength=500).pack(anchor="w", pady=(2, 0))
        modes = tk.Frame(hero, bg=self.PANEL_2)
        modes.grid(row=1, column=0, columnspan=2, sticky="ew", padx=12, pady=(0, 12))
        modes.columnconfigure(0, weight=1)
        selected = tk.Frame(modes, bg=self.PANEL)
        selected.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self._label(selected, "启动模式", 8, self.MUTED, "bold").pack(anchor="w", padx=14, pady=(9, 0))
        self._label(selected, "", 11, self.TEXT, "bold", textvariable=self.home_mode_title).pack(anchor="w", padx=14, pady=(1, 0))
        self._label(selected, "", 8, self.MUTED, textvariable=self.home_mode_detail).pack(anchor="w", padx=14, pady=(1, 9))
        self.start_btn = self._button(modes, "启动", self.start_selected, accent=True)
        self.start_btn.grid(row=0, column=1, sticky="ns", padx=(0, 3), ipadx=18)
        # Existing hotkey checks share the one visible home launch button.
        self.auto_btn = self.test_btn = self.start_btn

        controls = self._frame(left, self.PANEL)
        controls.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        controls.grid_columnconfigure(0, weight=1)
        self.mode_label = self._label(controls, "尚未选择运行模式", 10, self.MUTED, "bold")
        self.mode_label.grid(row=0, column=0, sticky="w", padx=18, pady=(14, 2))
        self._label(controls, "F10 启动挂机 · F8 启动靶场 · HOME 暂停 / 继续", 9, self.MUTED, wraplength=300, justify="left").grid(row=1, column=0, sticky="w", padx=18, pady=(0, 12))
        self.control_actions = tk.Frame(controls, bg=self.PANEL)
        self.control_actions.grid(row=0, column=1, rowspan=2, sticky="e", padx=8, pady=8)
        self.pause_btn = self._button(self.control_actions, "暂停", self.toggle_pause)
        self.pause_btn.pack(side="left", padx=4)
        self.stop_btn = self._button(self.control_actions, "停止", self.stop_run, danger=True)
        self.stop_btn.pack(side="left", padx=4)
        for button in (self.pause_btn, self.stop_btn):
            button.configure(padx=10, font=self._font(9, 'bold'), state="disabled")
        self.control_actions.grid_remove()

        pin = tk.Frame(controls, bg=self.PANEL)
        pin.grid(row=2, column=0, columnspan=2, sticky="ew", padx=18, pady=(0, 10))
        self._label(pin, "二级密码", 9, self.TEXT, "bold").pack(side="left")
        self.password_entry = tk.Entry(pin, textvariable=self.password_var, width=11, show="*",
                                       exportselection=False, justify="center", font=self._font(10, "bold"),
                                       bg=self.PANEL_2, fg=self.TEXT, insertbackground=self.TEXT, relief="flat")
        self.password_entry.pack(side="left", padx=8, ipady=4)
        self.password_save = self._button(pin, "加密保存", self._save_password)
        self.password_clear = self._button(pin, "清除", lambda: self._save_password(clear=True))
        for btn in (self.password_save, self.password_clear):
            btn.configure(padx=8, pady=4, font=self._font(9))
            btn.pack(side="left", padx=(0, 6))
        self._label(pin, "6–8 位数字 · 留空关闭自动填写", 8, self.MUTED).pack(side="left")

        logs = self._frame(left, self.PANEL)
        logs.grid(row=2, column=0, sticky="nsew")
        logs.grid_rowconfigure(2, weight=1)
        logs.grid_columnconfigure(0, weight=1)
        heading = tk.Frame(logs, bg=self.PANEL)
        heading.grid(row=0, column=0, sticky="ew", padx=14, pady=(8, 3))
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
        self.yolo_overlay_btn = tk.Checkbutton(heading, text="YOLO框", variable=self.yolo_overlay_var,
                                               font=self._font(9), bg=self.PANEL, fg=self.TEXT,
                                               activebackground=self.PANEL, selectcolor=self.PANEL_3,
                                               activeforeground=self.TEXT, command=self._toggle_yolo_overlay)
        self.yolo_overlay_btn.pack(side="left", padx=(0, 6))
        self.cue_label = self._label(logs, textvariable=self.cue_var, size=9, color=self.CYAN,
                                     wraplength=650, justify="left")
        self.cue_label.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 5))
        self.clear_btn = self._button(logs, "清空", self.clear_logs)
        self.clear_btn.configure(pady=2, padx=10, font=self._font(9))
        self.clear_btn.grid(row=0, column=0, sticky="e", padx=12, pady=(7, 4))
        self.log_text = tk.Text(logs, width=1, height=2, bg="#09121f", fg="#b9cbe6", insertbackground=self.CYAN,
                                relief="flat", bd=0, wrap="word", font=("Consolas", 9),
                                padx=14, pady=5, state="disabled")
        self.log_text.grid(row=2, column=0, sticky="nsew", padx=10, pady=(0, 10))

        # ---------- 右侧状态 ----------
        right = tk.Frame(home, bg=self.BG)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        self._label(right, "系统概览", 10, self.MUTED, "bold").grid(row=0, column=0, sticky="w", pady=(0, 8))
        self._stat_card(right, 1, "模型状态", self.model_var, "◇", self.BLUE)
        self._stat_card(right, 2, "推理设备", self.gpu_var, "✦", self.CYAN)
        self._stat_card(right, 3, "游戏窗口", self.window_var, "▣", self.GREEN)
        self._stat_card(right, 4, "运行时长", self.runtime_var, "◷", self.AMBER)

        tip = self._frame(right, self.PANEL_2)
        tip.grid(row=5, column=0, sticky="ew", pady=(10, 0))
        self._label(tip, "挂机累计", 10, self.TEXT, "bold").pack(anchor="w", padx=14, pady=(10, 3))
        self._label(tip, textvariable=self.damage_var, size=10, color=self.CYAN, weight="bold",
                    justify="left", wraplength=220).pack(anchor="w", padx=14)
        self._label(tip, self.BP_TIP, 9, self.MUTED, justify="left").pack(anchor="w", padx=14, pady=(5, 9))

        self._set_buttons(False)
        self._details_built = self._stats_built = self._settings_built = False

    def _on_main_tab_changed(self, _event=None):
        selected = self.main_tabs.select()
        page = self.root.nametowidget(selected) if selected else None
        if page is self.plan_page:
            self.open_plan()
        elif page is self.details_page:
            self.open_details()
        elif page is self.stats_page:
            self.open_stats()
        elif page is self.settings_page:
            self.open_settings()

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

    def open_details(self):
        if not self._details_built:
            self._build_details_page()
            self._details_built = True
        self.main_tabs.select(self.details_page)
        self._sync_detail_context()

    @staticmethod
    def _disable_combo_wheel(combo):
        """下拉框禁止滚轮改值，避免滚动页面时误选地图/策略。"""
        for sequence in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
            combo.bind(sequence, lambda event: 'break', add='+')

    def _scroll_body(self, tab):
        """设置内容可滚动；第 1 行留给始终可见的保存栏。"""
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)
        canvas = tk.Canvas(tab, bg=self.BG, highlightthickness=0, width=1, height=1)
        bar = ttk.Scrollbar(tab, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        canvas.grid(row=0, column=0, sticky='nsew')
        bar.grid(row=0, column=1, sticky='ns')
        body = tk.Frame(canvas, bg=self.BG)
        item = canvas.create_window(0, 0, anchor='nw', window=body)
        canvas.bind('<Configure>', lambda e: canvas.itemconfigure(item, width=e.width))
        body.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox(item)))

        def scroll(event):
            inside = event.widget is canvas or str(event.widget).startswith(str(canvas) + '.')
            if inside and not isinstance(event.widget, ttk.Combobox) and body.winfo_height() > canvas.winfo_height():
                canvas.yview_scroll(-1 if event.delta > 0 else 1, 'units')

        self.root.bind('<MouseWheel>', scroll, add='+')
        return body

    def _build_details_page(self):
        page = self._scroll_body(self.details_page)
        s = self.strategy
        self._label(page, textvariable=self.details_context, size=18, color=self.TEXT, weight="bold").pack(anchor="w", padx=22, pady=(18, 3))
        self._details_intro = self._label(page, size=9, color=self.MUTED, wraplength=860, justify="left")
        self._details_intro.pack(anchor="w", padx=22, pady=(0, 12))

        # ---------- 启动模式 ----------
        launch = self._frame(page, self.PANEL)
        launch.pack(fill="x", padx=18, pady=6)
        self._label(launch, "启动模式", 12, self.TEXT, "bold").pack(anchor="w", padx=16, pady=(12, 4))
        mode_row = tk.Frame(launch, bg=self.PANEL)
        mode_row.pack(anchor="w", padx=12, pady=(0, 10))
        for title, value in (("全自动挂机", "auto"), ("靶场测试", "test")):
            tk.Radiobutton(mode_row, text=title, value=value, variable=self.run_mode_var,
                           command=self._update_selected_mode, font=self._font(10, "bold"),
                           bg=self.PANEL, fg=self.TEXT, activebackground=self.PANEL,
                           selectcolor=self.PANEL_2, activeforeground=self.TEXT).pack(side="left", padx=(4, 14))

        # 切换入口时只显示对应页面；隐藏的控件仍保留尚未保存的选择。
        self._auto_details = tk.Frame(page, bg=self.BG)
        self._training_details = tk.Frame(page, bg=self.BG)
        # ---------- 模式开关 ----------
        modes = self._frame(self._auto_details, self.PANEL)
        modes.pack(fill="x", padx=18, pady=6)
        self._label(modes, "模式开关", 12, self.TEXT, "bold").pack(anchor="w", padx=16, pady=(12, 4))
        mode_toggles = tk.Frame(modes, bg=self.PANEL)
        mode_toggles.pack(anchor="w", padx=12, pady=(0, 8))
        for field, title in (("arcade_mode", "街机模式"), ("competitive_mode", "竞技模式"), ("normal_mode", "普通模式")):
            var = tk.BooleanVar(value=getattr(s, field))
            self._detail_vars[field] = var
            tk.Checkbutton(mode_toggles, text=title, variable=var,
                           command=lambda field=field: self._sync_detail_modes(field),
                           font=self._font(10), bg=self.PANEL, fg=self.TEXT, activebackground=self.PANEL,
                           selectcolor=self.PANEL_3, activeforeground=self.TEXT).pack(side="left", padx=8, pady=6)
        self._label(modes, "街机模式可独立开启（选择街机后其它模式自动关闭）；竞技/街机固定单四，仅普通模式可自选队伍。",
                    8, self.MUTED, wraplength=820, justify="left").pack(anchor="w", padx=16, pady=(0, 10))

        # ---------- 训练岛专用设置 ----------
        training_box = self._frame(self._training_details, self.PANEL)
        training_box.pack(fill="x", padx=18, pady=6)
        self._label(training_box, "训练岛设置（仅 F8 靶场测试使用）", 12, self.TEXT, "bold").pack(anchor="w", padx=16, pady=(11, 2))
        training_row = tk.Frame(training_box, bg=self.PANEL)
        training_row.pack(anchor="w", padx=12, pady=(2, 3))
        self._label(training_row, "训练岛目标", 9, self.MUTED).pack(side="left", padx=(4, 8))
        training_var = tk.StringVar(value=s.training_area)
        self._detail_vars["training_area"] = training_var
        self._training_area_combo = ttk.Combobox(training_row, textvariable=training_var, state="readonly",
                                                  values=list(TRAINING_AREAS), width=18, font=self._font(9))
        self._training_area_combo.pack(side="left")
        self._disable_combo_wheel(self._training_area_combo)
        self._training_solo = tk.Checkbutton(training_box, variable=self.solo_var, bg=self.PANEL,
            fg=self.TEXT, font=self._font(9), text='检视背包、拾取、换弹和遇敌点射（与控制台单排开关同步）')
        self._training_solo.pack(anchor='w', padx=12, pady=3)
        self._label(training_box, "在全图标记屋顶，接近后以原标点放大，精标同一栋房屋。",
                    8, self.MUTED).pack(anchor="w", padx=16, pady=(1, 10))

        # ---------- 高级功能 ----------
        adv = self._frame(self._auto_details, self.PANEL)
        adv.pack(fill="x", padx=18, pady=6)
        self._label(adv, "高级功能", 12, self.TEXT, "bold").pack(anchor="w", padx=16, pady=(12, 4))
        adv_row = tk.Frame(adv, bg=self.PANEL)
        adv_row.pack(anchor="w", padx=12, pady=(0, 4))
        for field, title in (("daily_supply", "每日补给领取"), ("empty_inventory_fallback", "空包补点"),
                             ("force_resource_fallback", "强制补点"), ("circle_loop", "自动跑圈"),
                             ("resource_walk", "资源点连走")):
            var = tk.BooleanVar(value=getattr(s, field))
            self._detail_vars[field] = var
            tk.Checkbutton(adv_row, text=title, variable=var,
                           command=lambda field=field: self._sync_detail_toggles(field),
                           font=self._font(10), bg=self.PANEL, fg=self.TEXT, activebackground=self.PANEL,
                           selectcolor=self.PANEL_3, activeforeground=self.TEXT).pack(side="left", padx=8, pady=5)
        time_row = tk.Frame(adv, bg=self.PANEL)
        time_row.pack(anchor="w", padx=16, pady=(2, 2))
        self._label(time_row, "每日补给时间", 9, self.MUTED).pack(side="left")
        time_var = tk.StringVar(value=s.daily_supply_time)
        self._detail_vars["daily_supply_time"] = time_var
        tk.Entry(time_row, textvariable=time_var, width=8, justify="center", font=self._font(10, "bold"),
                 bg=self.PANEL_2, fg=self.TEXT, insertbackground=self.TEXT, relief="flat",
                 bd=0).pack(side="left", padx=8, ipady=3)
        self._label(time_row, "HH:MM（北京时间）", 8, self.MUTED).pack(side="left")
        self._label(adv, "自动跑圈只使用进圈方式/进圈标点；阶段识别缺失时反跑会等待，不盲跑。"
                          "资源点连走需单独开启，开启后空包/强制补点才会在大地图标出下一个点位。",
                    8, self.MUTED, wraplength=860, justify="left").pack(anchor="w", padx=16, pady=(0, 10))

        # ---------- 地图与策略 ----------
        strat = self._frame(self._auto_details, self.PANEL)
        strat.pack(fill="x", padx=18, pady=6, before=adv)
        self._label(strat, "地图与策略", 12, self.TEXT, "bold").pack(anchor="w", padx=16, pady=(12, 4))
        grid = tk.Frame(strat, bg=self.PANEL)
        grid.pack(anchor="w", padx=12, pady=(0, 6))
        rows = (
            ("map_name", "地图", ()),
            ("perspective", "人称选择", list(PERSPECTIVE_OPTIONS)),
            ("team_play_mode", "队伍选择", list(TEAM_PLAY_MODE_OPTIONS)),
            ("damage_mode", "打伤害", list(DAMAGE_MODE_OPTIONS)),
            ("circle_entry_mode", "进圈方式", list(CIRCLE_ENTRY_MODE_OPTIONS)),
            ("circle_target_mode", "进圈标点", list(CIRCLE_TARGET_MODE_OPTIONS)),
        )
        for i, (field, title, options) in enumerate(rows):
            col = (i % 2) * 2
            row = i // 2
            self._label(grid, title, 9, self.MUTED).grid(row=row, column=col, sticky="w", padx=(6, 8), pady=5)
            current = getattr(s, field)
            var = self._bp_map if field == "map_name" else tk.StringVar(value=current)
            self._detail_vars[field] = var
            combo = ttk.Combobox(grid, textvariable=var, state="readonly", values=options, width=16,
                                 font=self._font(9))
            combo.grid(row=row, column=col + 1, sticky="w", padx=(0, 16), pady=4)
            self._disable_combo_wheel(combo)
            if field == 'map_name':
                self._map_choice = combo
            elif field == 'team_play_mode':
                self._team_choice = combo
        self._map_summary = self._label(strat, size=9, color=self.MUTED, wraplength=820, justify='left')
        self._map_summary.pack(anchor='w', padx=18, pady=(0, 4))
        self._refresh_bp_maps()
        self._label(strat, "二级密码请在控制台主页填写，挂机和靶场共用。", 9, self.MUTED).pack(
            anchor="w", padx=18, pady=(2, 6))

        actions = tk.Frame(self.details_page, bg=self.BG)
        actions.grid(row=1, column=0, columnspan=2, sticky='ew', padx=18, pady=(6, 12))
        self._button(actions, "保存细节设置", self.save_details, accent=True).pack(side="left", padx=2)
        self._button(actions, "恢复默认", self._reset_details).pack(side="left", padx=8)
        self._detail_status = self._label(actions, "", 9, self.MUTED)
        self._detail_status.pack(side="left", padx=10)
        self._sync_detail_toggles()
        self._sync_detail_context()

    @staticmethod
    def _bp_maps(groups):
        return tuple(name for name in MAP_CODES if groups.get(f'{name} · BP'))

    def _refresh_bp_maps(self):
        groups = profiles(self.points)
        names = self._bp_maps(groups)
        self._map_choice.configure(values=names, state='readonly' if names else 'disabled')
        counts = '、'.join(f'{name} {len(groups[name + " · BP"])}' for name in names)
        missing = '、'.join(name for name in MAP_CODES if name not in names)
        text = f'地图点位：{counts}。' if names else '未载入地图点位，请在任务计划中重新载入点位。'
        if names and missing:
            text += f'{missing}暂无可用点位。'
        self._map_summary.configure(text=text + '与任务计划共用选择，普通模式会识别并切换到目标地图。')

    def _sync_detail_context(self):
        if not hasattr(self, '_auto_details'):
            return
        training = self.run_mode_var.get() == 'test'
        self.details_context.set('细节设置 · 靶场测试' if training else '细节设置 · 全自动挂机')
        self._details_intro.configure(text='训练岛使用独立地图，保存训练目标不会更改全自动地图。' if training else
                                      '仅普通模式可自选队伍。保存后下次启动生效。')
        visible, hidden = (self._training_details, self._auto_details) if training else (
            self._auto_details, self._training_details)
        hidden.pack_forget()
        visible.pack(fill='x')

    def _sync_detail_modes(self, selected):
        # 以本次点击为准；重复点选当前模式也不能取消唯一选择。
        for field in ("arcade_mode", "competitive_mode", "normal_mode"):
            self._detail_vars[field].set(field == selected)
        self._sync_detail_toggles()

    def _sync_detail_toggles(self, changed=None):
        vars_ = self._detail_vars
        if vars_["empty_inventory_fallback"].get() and vars_["force_resource_fallback"].get():
            # 手动切换时采用新选择；读取旧配置时仍以空包优先。
            clear = "empty_inventory_fallback" if changed == "force_resource_fallback" else "force_resource_fallback"
            vars_[clear].set(False)
        locked = not vars_["normal_mode"].get()
        if locked:
            vars_["team_play_mode"].set("单四模式")
        self._team_choice.configure(state='disabled' if locked else 'readonly')

    def _collect_details(self):
        vars_ = self._detail_vars
        if self.run_mode_var.get() == 'test':
            return replace(self.strategy, training_area=vars_['training_area'].get()).validate()
        data = {field: vars_[field].get() for field in vars_ if field in StrategySettings.__dataclass_fields__}
        data['training_area'] = self.strategy.training_area
        data['secondary_password'] = self.strategy.secondary_password
        return StrategySettings(**data).validate()

    def save_details(self):
        try:
            settings = self._collect_details()
            plan = replace(self.plan, profile=f'{settings.map_name} · BP')
            if plan != self.plan and not profiles(self.points).get(plan.profile):
                raise ValueError('该地图没有可用点位，请先在任务计划中载入并保存点位')
            save_strategy(settings)
            if plan != self.plan:
                try:
                    save_plan(plan, self.points)
                except (OSError, ValueError):
                    save_strategy(self.strategy)
                    raise
                self.plan = plan
                self._update_plan_hint()
        except (OSError, ValueError) as exc:
            if self._detail_status is not None:
                self._detail_status.configure(text=f"保存失败：{exc}", fg=self.RED)
            return False
        self.strategy = settings
        if self.run_mode_var.get() == "auto":
            self.home_mode_detail.set(self._auto_mode_detail())
        else:
            self.home_mode_detail.set(self._training_mode_detail())
        if self._detail_status is not None:
            self._detail_status.configure(text="已保存；下次启动任务生效。", fg=self.GREEN)
        if self.run_mode_var.get() == 'test':
            self._append_log(f'训练岛目标已保存：{settings.training_area}')
            return True
        self._append_log(f"细节设置已保存：{settings.map_name} · {settings.mode_label} · 补给{'开' if settings.daily_supply else '关'} · "
                         f"补点={'空包' if settings.empty_inventory_fallback else ('强制' if settings.force_resource_fallback else '关')} · "
                         f"队伍 {settings.team_play_mode} · 进圈 {settings.circle_entry_mode}/{settings.circle_target_mode}")
        return True

    def _reset_details(self):
        defaults = StrategySettings()
        for field, var in self._detail_vars.items():
            if field == 'map_name' or (field == 'training_area') != (self.run_mode_var.get() == 'test'):
                continue
            value = getattr(defaults, field, None)
            if value is not None:
                var.set(value)
        self._sync_detail_toggles()
        self._sync_detail_context()
        if self._detail_status is not None:
            self._detail_status.configure(text="已填回默认值，点击「保存细节设置」后生效。", fg=self.AMBER)

    def open_stats(self):
        if not self._stats_built:
            page = self.stats_page
            for col in range(4):
                page.columnconfigure(col, weight=1, uniform="stats")
            self._label(page, "数据总览", 18, self.TEXT, "bold").grid(row=0, column=0, columnspan=4, sticky="w", padx=22, pady=(18, 3))
            self._label(page, "运行时间为本次任务时长。挂机对局、BP 和伤害在返回大厅后累计，重启后保留。", 9, self.MUTED).grid(row=1, column=0, columnspan=4, sticky="w", padx=22, pady=(0, 14))
            self._stats_values = []
            for i, (title, color) in enumerate((("运行时间", self.BLUE), ("累计对局", self.CYAN), ("累计 BP", self.AMBER), ("累计伤害", self.GREEN))):
                card = self._frame(page, self.PANEL)
                card.grid(row=2, column=i, sticky="nsew", padx=8, pady=7, ipady=12)
                self._label(card, title, 10, self.MUTED, "bold").pack(pady=(9, 5))
                value = tk.StringVar(value="")
                self._label(card, textvariable=value, size=20, color=color, weight="bold").pack(pady=(0, 9))
                self._stats_values.append(value)
            self._bp_hint = tk.StringVar()
            self._label(page, textvariable=self._bp_hint, size=9, color=self.MUTED).grid(row=3, column=0, columnspan=4, sticky="w", padx=22, pady=10)
            self._damage_hint = tk.StringVar()
            self._label(page, textvariable=self._damage_hint, size=9, color=self.MUTED).grid(row=4, column=0, columnspan=4, sticky="w", padx=22)
            self._label(page, self.BP_TIP, 10, self.AMBER, justify="left").grid(row=5, column=0, columnspan=4, sticky="w", padx=22, pady=20)
            self._stats_built = True
        self.main_tabs.select(self.stats_page)
        if not getattr(self, "_stats_timer_started", False):
            self._stats_timer_started = True
            self._refresh_stats_page()

    def _refresh_stats_page(self):
        if not self._stats_built or self.closing:
            self._stats_timer_started = False
            return
        state = getattr(getattr(self.controller, 'damage_gate', None), 'state', None)
        self._stats_values[0].set(self.runtime_var.get())
        self._stats_values[1].set(str(state.total_matches) if state else '—')
        self._stats_values[2].set(f'{state.total_bp:,}' if state and state.bp_matches else '—')
        self._stats_values[3].set(f'{state.total_damage:,}' if state and state.damage_matches else '—')
        if not state or not state.total_matches:
            self._damage_hint.set('未确认的伤害不计入累计值')
            self._bp_hint.set('等待首局结算 · 仅累计连续两帧确认的 BP 收益')
        else:
            last = '未确认' if state.last_bp is None else f'+{state.last_bp:,}'
            self._bp_hint.set(f'上局 BP：{last}   ·   已确认 {state.bp_matches} / {state.total_matches} 局   ·   未确认的收益不计入累计值')
            damage = '未确认' if state.last_damage is None else f'{state.last_damage:,}'
            self._damage_hint.set(f'上局伤害：{damage}   ·   已确认 {state.damage_matches} / {state.total_matches} 局   ·   未确认的伤害不计入累计值')
        self.root.after(1000, self._refresh_stats_page)

    def _show_recovery_notice(self, path, message):
        if self.closing:
            return
        self._recovery_path = Path(path) if path else locate_settings()
        reason = message.partition('。')[0].split('\n')[0].strip()
        if len(reason) > 44:
            reason = reason[:43] + '…'
        self.recovery_label.configure(text=f'⚠  PUBG 配置未恢复  ·  {reason}')
        self.recovery_banner.pack(before=self.main_tabs, fill='x', padx=24, pady=(0, 8))

    def _clear_recovery_notice(self, path):
        if self._recovery_path == path:
            self.recovery_banner.pack_forget()
            self._recovery_path = None

    def _open_recovery_settings(self):
        path = self._recovery_path
        self.open_settings()
        self.settings_tabs.select(self.pubg_page)
        if path:
            self._pubg_path_var.set(str(path))
        self._load_pubg_config()

    def open_settings(self):
        if not self._settings_built:
            page = self.settings_page
            head = tk.Frame(page, bg=self.BG)
            head.pack(fill="x", padx=22, pady=(6, 4))
            self._label(head, "设置与环境", 18, self.TEXT, "bold").pack(side="left")
            def export_logs():
                target = filedialog.asksaveasfilename(parent=self.root, title="导出运行日志", defaultextension=".txt", filetypes=(("文本文件", "*.txt"), ("所有文件", "*.*")))
                if not target:
                    return
                try:
                    content = self.log_text.get("1.0", "end-1c")
                    Path(target).write_text(content + ("\n" if content else ""), encoding="utf-8-sig")
                    messagebox.showinfo("日志已导出", f"已保存到：\n{target}", parent=self.root)
                except OSError as exc:
                    messagebox.showerror("导出失败", str(exc), parent=self.root)
            self._button(head, "导出日志", export_logs).pack(side="right")
            self._nav_button(head, '对局日志', self._open_match_logs, icon='archive', compact=True).pack(
                side='right', padx=8)
            style = ttk.Style(self.root)
            style.configure("Inner.TNotebook", background=self.BG, borderwidth=0)
            style.configure("Inner.TNotebook.Tab", background=self.PANEL_2, foreground=self.MUTED, padding=(14, 8), font=self._font(9, "bold"))
            style.map("Inner.TNotebook.Tab", background=[("selected", self.BLUE)], foreground=[("selected", "#06101d")])
            tabs = self.settings_tabs = ttk.Notebook(page, style="Inner.TNotebook")
            tabs.pack(fill="both", expand=True, padx=18, pady=(0, 8))
            env = tk.Frame(tabs, bg=self.BG)
            pubg = self.pubg_page = tk.Frame(tabs, bg=self.BG)
            tabs.add(env, text="环境检测")
            tabs.add(pubg, text="PUBG 配置")

            env.columnconfigure(1, weight=1)
            self._label(env, "只读取环境与 PUBG 状态，不会修改或启动游戏。", 9, self.MUTED).grid(row=0, column=0, columnspan=2, sticky="w", padx=18, pady=14)
            env_text = tk.StringVar(value="点击“开始检测”后显示检查结果。")
            self._label(env, textvariable=env_text, justify="left", anchor="nw", wraplength=760).grid(row=1, column=0, columnspan=2, sticky="nw", padx=18, pady=8)
            def check_environment():
                model = Path(Config.MODEL_PATH)
                image_dir = Path(Config.IMAGE_DIR)
                try:
                    running = "运行中（配置写入受保护）" if game_running() else "未运行"
                except Exception as exc:
                    running = f"状态未知：{exc}（配置写入将被阻止）"
                model_status = "就绪" if model.is_file() else "缺失"
                image_count = sum(1 for item in image_dir.rglob('*') if item.is_file()) if image_dir.exists() else 0
                hwnd = find_pubg_window()
                groups = profiles(self.points)
                env_text.set("\n".join((
                    f"Python：{__import__('sys').version.split()[0]}", f"检测模型：{model_status} · {model}",
                    f"图像资源：{image_count} 个文件 · {image_dir}",
                    f"地图点位：{sum(map(len, groups.values()))} 个 · {self.plan.map_name} {len(groups.get(self.plan.profile, []))} 个",
                    f"PUBG：{running}", f"游戏客户区：{describe_window(hwnd)}", f"推理设备：{self.gpu_var.get()}")))
            self._button(env, "开始检测", check_environment, accent=True).grid(row=2, column=0, sticky="w", padx=18, pady=14)

            path_var = self._pubg_path_var = tk.StringVar()
            result_var = tk.StringVar()
            manual_var = tk.StringVar()
            notice_var = tk.StringVar()
            default_notice = 'F10 / F8 启动前自动备份，游戏退出后恢复原配置和键位。手动备份不会被任务覆盖。'

            def load_config(notice=''):
                manual_var.set('')
                notice_var.set(default_notice)
                try:
                    path = locate_settings(path_var.get().strip() or None)
                    if not path:
                        result_var.set('未找到 GameUserSettings.ini，请选择配置文件。')
                        return
                    path_var.set(str(path))
                    summary = describe_settings(read_pubg_values(path))
                    backup = path.with_suffix('.ini.afk-backup')
                    if backup.exists() or backup.is_symlink():
                        notice = '有待处理的任务备份。可选「恢复任务备份」，或选「归档旧备份」保留当前配置。'
                    else:
                        self._clear_recovery_notice(path)
                    result_var.set(summary)
                    notice_var.set(notice or default_notice)
                    manual = path.with_suffix('.ini.manual-backup')
                    if manual.is_symlink():
                        manual_var.set('手动备份路径异常，不能使用。')
                    elif manual.is_file():
                        stamp = datetime.fromtimestamp(manual.stat().st_mtime).strftime('%Y-%m-%d %H:%M')
                        manual_var.set(f'手动备份：{stamp} · 不确定用哪份自动备份时，可选择「恢复手动备份」。')
                    else:
                        manual_var.set('暂无手动备份。请在游戏退出后，备份你确认无误的个人配置。')
                except (OSError, ValueError) as exc:
                    result_var.set(f'读取失败：{exc}')

            def browse_config():
                selected = filedialog.askopenfilename(parent=self.root, title="选择 PUBG GameUserSettings.ini", filetypes=(("INI 配置", "GameUserSettings.ini"), ("所有文件", "*.*")))
                if selected:
                    path_var.set(selected)
                    load_config()
            pubg.columnconfigure(1, weight=1)
            self._label(pubg, "配置文件", 10, self.MUTED).grid(row=0, column=0, sticky="w", padx=16, pady=2)
            tk.Entry(pubg, textvariable=path_var, font=self._font(9), bg=self.PANEL_2, fg=self.TEXT, insertbackground=self.TEXT, relief="flat").grid(row=0, column=1, sticky="ew", padx=8, pady=4)
            choose = self._button(pubg, "选择", browse_config)
            choose.configure(pady=5)
            choose.grid(row=0, column=2, padx=8, pady=4)
            self._label(pubg, "任务固定配置", 10, self.MUTED).grid(row=1, column=0, sticky="w", padx=16, pady=2)
            self._label(pubg, FIXED_DESCRIPTION, 10, self.TEXT).grid(row=1, column=1, columnspan=2, sticky="w", padx=8)
            self._label(pubg, "任务画面", 10, self.MUTED).grid(row=2, column=0, sticky="w", padx=16, pady=2)
            self._label(pubg, DISPLAY_DESCRIPTION, 10, self.TEXT).grid(row=2, column=1, columnspan=2, sticky="w", padx=8)

            def restore_afk():
                try:
                    if self.started_at:
                        raise RuntimeError('请先停止任务。')
                    session = AutoGameSession(path_var.get().strip() or None)
                    if not messagebox.askyesno('恢复任务备份', f'用上次任务前的备份替换当前配置？\n{session.path}', parent=self.root):
                        return
                    session.restore_pending()
                    self._clear_recovery_notice(session.path)
                    load_config('已恢复任务前的配置。')
                except Exception as exc:
                    messagebox.showerror('无法恢复任务备份', str(exc), parent=self.root)

            def archive_afk():
                try:
                    if self.started_at:
                        raise RuntimeError('请先停止任务。')
                    session = AutoGameSession(path_var.get().strip() or None)
                    if not messagebox.askyesno('归档旧备份',
                            f'保留当前配置，不还原旧备份？\n{session.path}\n旧备份会改名保存在同一目录。', parent=self.root):
                        return
                    archive = session.archive_pending()
                    self._clear_recovery_notice(session.path)
                    load_config(f'已保留当前配置；旧备份已归档：{archive.name}')
                except Exception as exc:
                    messagebox.showerror('无法归档旧备份', str(exc), parent=self.root)

            def manual_backup(restore=False):
                try:
                    if self.started_at or self.stopping:
                        raise RuntimeError('请先停止任务。')
                    snapshot = ManualBackup(path_var.get().strip() or None)
                    saved_at = snapshot.preview()
                    if restore:
                        if saved_at is None:
                            raise FileNotFoundError('没有可用的手动备份，请先创建手动备份。')
                        stamp = saved_at.strftime('%Y-%m-%d %H:%M')
                        if not messagebox.askyesno('恢复手动备份',
                                f'用 {stamp} 的手动备份替换当前配置及键位？\n{snapshot.path}\n'
                                '手动备份会保留。如有待处理的任务备份，将先归档。', parent=self.root):
                            return
                        archive = snapshot.restore()
                        self._pending_restores.pop(snapshot.path, None)
                        load_config(f'已恢复手动备份。任务备份已归档：{archive.name}' if archive else '已恢复手动备份，可重复使用。')
                    else:
                        replace = saved_at is not None
                        if replace and not messagebox.askyesno('覆盖手动备份',
                                f'用当前游戏配置和键位替换 {saved_at:%Y-%m-%d %H:%M} 的手动备份？\n{snapshot.backup}', parent=self.root):
                            return
                        snapshot.create(replace=replace)
                        load_config('已手动备份当前配置和键位。')
                except (OSError, ValueError, RuntimeError) as exc:
                    messagebox.showerror('恢复手动备份失败' if restore else '手动备份失败', str(exc), parent=self.root)

            self._label(pubg, textvariable=result_var, size=9, color=self.MUTED, wraplength=780, justify="left").grid(
                row=3, column=0, columnspan=3, sticky="w", padx=16, pady=3)
            buttons = tk.Frame(pubg, bg=self.BG)
            buttons.grid(row=4, column=0, columnspan=3, sticky="w", padx=12, pady=4)
            for label, command in (("读取当前", load_config), ("手动备份", manual_backup),
                                   ("恢复手动备份", lambda: manual_backup(True)),
                                   ("恢复任务备份", restore_afk), ("归档旧备份", archive_afk)):
                button = self._button(buttons, label, command)
                button.configure(pady=5, padx=12)
                button.pack(side="left", padx=4)
            self._label(pubg, textvariable=manual_var, size=9, color=self.TEXT, wraplength=780, justify="left").grid(
                row=5, column=0, columnspan=3, sticky="w", padx=16, pady=1)
            self._label(pubg, textvariable=notice_var, size=9, color=self.MUTED, wraplength=780, justify="left").grid(
                row=6, column=0, columnspan=3, sticky="w", padx=16, pady=1)
            self._load_pubg_config = load_config
            load_config()
            self._settings_built = True
        self.main_tabs.select(self.settings_page)

    def _update_plan_hint(self):
        p = self.plan
        count = len(profiles(getattr(self, 'points', [] )).get(p.profile, []))
        clock = f'北京时间 {p.start} 开 · {p.stop} 停' if p.enabled else '定时关闭'
        self.plan_hint.set(f'{p.map_name}  |  {count} 个点位  |  {clock}' + ('  |  落地左键' if p.fireEnabled else ''))

    def open_plan(self):
        from PIL import ImageTk
        if self._plan_window is not None:
            self.main_tabs.select(self.plan_page)
            return
        self._plan_window = self.plan_page
        win = self._scroll_body(self.plan_page)
        self.main_tabs.select(self.plan_page)
        win.columnconfigure(0, weight=1)
        win.rowconfigure(1, weight=1)

        points = self.points
        groups = profiles(points)
        profile = self._bp_map
        enabled = tk.BooleanVar(win, self.plan.enabled)
        fire = tk.BooleanVar(win, self.plan.fireEnabled)
        start, stop, grace, interval = [tk.StringVar(win, str(v)) for v in
                                      (self.plan.start, self.plan.stop, self.plan.graceMinutes, self.plan.fireIntervalSec)]

        header = tk.Frame(win, bg=self.PANEL_2, padx=20, pady=14)
        header.grid(row=0, column=0, sticky='ew', padx=16, pady=(16, 10))
        self._label(header, '地图点位控制', 15, self.TEXT, 'bold').pack(anchor='w')
        self._label(header, '可使用资源、房区和厕所点位 · 普通模式自动核对地图 · 设置保存后生效', 9, self.MUTED).pack(anchor='w', pady=(3, 0))

        content = tk.Frame(win, bg=self.BG)
        content.grid(row=1, column=0, sticky='nsew', padx=16)
        content.columnconfigure(0, weight=11, uniform='settings')
        content.columnconfigure(1, weight=10, uniform='settings')
        content.rowconfigure(0, weight=1)
        map_card = self._frame(content, self.PANEL)
        map_card.grid(row=0, column=0, sticky='nsew', padx=(0, 6))
        map_card.columnconfigure(0, weight=1)
        self._label(map_card, '地图点位组', 11, self.TEXT, 'bold').grid(row=0, column=0, sticky='w', padx=16, pady=(14, 4))
        picker = ttk.Combobox(map_card, textvariable=profile, state='readonly', values=self._bp_maps(groups), font=self._font(10))
        picker.grid(row=1, column=0, sticky='ew', padx=16, pady=(3, 10))
        self._disable_combo_wheel(picker)
        canvas = tk.Label(map_card, bg=self.BG, bd=0)
        canvas.grid(row=2, column=0, sticky='n', padx=12)
        caption = self._label(map_card, size=9, color=self.MUTED, justify='left', wraplength=370)
        caption.grid(row=3, column=0, sticky='ew', padx=16, pady=(8, 12))

        settings = tk.Frame(content, bg=self.BG)
        settings.grid(row=0, column=1, sticky='nsew', padx=(6, 0))
        settings.columnconfigure(0, weight=1)
        schedule = self._frame(settings, self.PANEL)
        schedule.grid(row=0, column=0, sticky='ew', pady=(0, 8))
        schedule.columnconfigure(0, weight=1)
        self._label(schedule, '自动计划', 11, self.TEXT, 'bold').grid(row=0, column=0, sticky='w', padx=14, pady=(12, 4))
        tk.Checkbutton(schedule, text='启用北京时间定时', variable=enabled, font=self._font(10, 'bold'),
                       bg=self.PANEL, fg=self.TEXT, activebackground=self.PANEL, selectcolor=self.PANEL_2,
                       activeforeground=self.TEXT).grid(row=1, column=0, sticky='w', padx=10, pady=(0, 5))

        def field(parent, row, title, var, suffix=''):
            self._label(parent, title, 9, self.MUTED).grid(row=row, column=0, sticky='w', padx=14, pady=5)
            entry = tk.Entry(parent, textvariable=var, width=10, font=self._font(10, 'bold'), justify='center',
                             bg=self.PANEL_2, fg=self.TEXT, insertbackground=self.TEXT, relief='flat', bd=0)
            entry.grid(row=row, column=1, sticky='e', padx=(4, 8), pady=5, ipady=5)
            if suffix:
                self._label(parent, suffix, 8, self.MUTED).grid(row=row, column=2, sticky='w', padx=(0, 12))

        field(schedule, 2, '每日开始', start, 'HH:MM')
        field(schedule, 3, '每日停止', stop, 'HH:MM')
        field(schedule, 4, '局末等待', grace, '分钟')
        self._label(schedule, '每天触发一次；控制台需保持开启。', 8, self.MUTED).grid(row=5, column=0, columnspan=3, sticky='w', padx=14, pady=(2, 11))

        landing = self._frame(settings, self.PANEL)
        landing.grid(row=1, column=0, sticky='ew')
        landing.columnconfigure(0, weight=1)
        self._label(landing, '落地操作', 11, self.TEXT, 'bold').grid(row=0, column=0, sticky='w', padx=14, pady=(11, 3))
        tk.Checkbutton(landing, text='启用落地左键', variable=fire, font=self._font(10, 'bold'),
                       bg=self.PANEL, fg=self.TEXT, activebackground=self.PANEL, selectcolor=self.PANEL_2,
                       activeforeground=self.TEXT).grid(row=1, column=0, sticky='w', padx=10)
        field(landing, 2, '点击间隔', interval, '秒')
        self._label(landing, '单排拾枪优先；地图打开时暂停点击。', 8, self.MUTED).grid(row=3, column=0, sticky='w', padx=14, pady=(1, 10))

        note = self._label(settings, size=9, color=self.AMBER, wraplength=350, justify='left')
        note.grid(row=2, column=0, sticky='ew', pady=(8, 2))
        actions = tk.Frame(self.plan_page, bg=self.BG)
        actions.grid(row=1, column=0, columnspan=2, sticky='ew', padx=16, pady=(8, 14))
        actions.columnconfigure(0, weight=1)

        def render(*_):
            name = f'{profile.get()} · BP'
            targets = groups.get(name, [])
            try:
                image = preview(name, targets)
            except OSError as exc:
                canvas.configure(image='', text=f'地图预览读取失败：{exc}', wraplength=340)
            else:
                canvas.image = ImageTk.PhotoImage(image, master=win)
                canvas.configure(image=canvas.image, text='')
            if not targets:
                summary = '该地图没有可用点位，无法启动全自动任务。'
            else:
                counts = [f'{label} {sum(t["kind"] == kind for t in targets)}'
                          for kind, label in POINT_LABELS.items() if any(t['kind'] == kind for t in targets)]
                summary = f'{len(targets)} 个点位  ·  ' + ' / '.join(counts)
            caption.configure(text=summary)

        profile.trace_add('write', render)
        render()

        def close():
            self.main_tabs.select(self.home_page)

        def reload_points():
            nonlocal points, groups
            try:
                imported = read_points(include_extra=True)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                note.configure(text=f'点位读取失败：{exc}')
                return
            points, groups = imported, profiles(imported)
            names = self._bp_maps(groups)
            picker.configure(values=names)
            if names and profile.get() not in names:
                profile.set(names[0])
            render()
            note.configure(text=f'已载入 {sum(map(len, groups.values()))} 个点位。')

        def save():
            try:
                if profile.get() not in self._bp_maps(groups):
                    raise ValueError('请选择有可用点位的地图')
                plan = replace(self.plan, enabled=enabled.get(), profile=f'{profile.get()} · BP', start=start.get().strip(),
                               stop=stop.get().strip(), graceMinutes=int(grace.get()), fireEnabled=fire.get(),
                               fireIntervalSec=float(interval.get()))
                save_plan(plan, points)
            except (OSError, ValueError) as exc:
                note.configure(text=f'保存失败：{exc}')
                return
            self.plan, self.points = plan, points
            self.strategy = replace(self.strategy, map_name=profile.get())
            if self._details_built:
                self._refresh_bp_maps()
            self._previous_tick = None
            self._update_plan_hint()
            self._append_log(f'任务设置已保存：{self.plan_hint.get()}')
            note.configure(text='已保存。定时立即生效，地图和落地操作下次启动生效。', fg=self.GREEN)

        self._button(actions, '重新载入点位', reload_points).grid(row=0, column=1, padx=(0, 8))
        self._nav_button(actions, '返回控制台', close, icon='dashboard').grid(row=0, column=2, padx=(0, 8))
        self._button(actions, '保存设置', save, accent=True).grid(row=0, column=3)

    def _schedule_tick(self):
        if self._stop_deadline is not None:
            if time.monotonic() >= self._stop_deadline and not self.stopping:
                self._append_log('局末等待已超时，停止当前任务。')
                self.stop_run('局末等待超时')
            return
        if not self.plan.enabled or self.controller is None:
            return
        now = datetime.now(BEIJING)
        if self._previous_tick is None and now.strftime('%H:%M') == self.plan.stop:
            self._previous_tick = now - timedelta(seconds=1)
        due = self.plan.due(now, self._previous_tick)
        self._previous_tick = now
        if not due:
            return
        action, self.plan = due
        try:
            save_plan(self.plan, self.points)
        except (OSError, ValueError) as exc:
            self._append_log(f'无法保存定时记录，本次不自动启动：{exc}')
            if action == 'start':
                return
        if action == 'start':
            if (self.auto_btn.cget('state') == 'normal' and not self.started_at
                    and self.main_tabs.select() != str(self.plan_page)):
                self._append_log('已到北京时间自动开始时刻。')
                self.start_auto()
            else:
                self._append_log('定时启动已跳过：任务忙或正在设置。')
        elif self._auto_running and not self.stopping:
            self.controller.stop_after_match = True
            if self.controller.damage_gate.state.active and self.plan.graceMinutes:
                self._stop_deadline = time.monotonic() + 60 * self.plan.graceMinutes
                self.plan_hint.set(f'定时停止 · 等待本局结束，最多 {self.plan.graceMinutes} 分钟')
                self._append_log(self.plan_hint.get())
            else:
                self.stop_run('定时停止')

    def _open_match_logs(self):
        folder = Config.ROOT_DIR / 'logs' / 'matches'
        try:
            folder.mkdir(parents=True, exist_ok=True)
            os.startfile(str(folder))
        except OSError as exc:
            messagebox.showerror('无法打开对局日志', str(exc), parent=self.root)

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
        self._sync_notebook_styles()
        for btn in (self.auto_btn, self.test_btn, self.stop_btn):
            btn.configure(fg="#06101d" if self.dark else "#ffffff", disabledforeground="#aec4df" if not self.dark else "#284260")
        self.theme_btn.configure(text="亮色玻璃" if self.dark else "曜石暗镜")
    def _sync_notebook_styles(self):
        style = ttk.Style(self.root)
        for name in ("Main.TNotebook", "Inner.TNotebook", "Bot.TNotebook"):
            style.configure(name, background=self.BG, fieldbackground=self.BG,
                            borderwidth=0, tabmargins=(0, 0, 0, 0),
                            lightcolor=self.BG, darkcolor=self.BG, bordercolor=self.BG)
        for name in ("Main.TNotebook.Tab", "Inner.TNotebook.Tab", "Bot.TNotebook.Tab"):
            style.configure(name, background=self.PANEL_2, foreground=self.MUTED,
                            padding=(16, 9), font=self._font(9, "bold"),
                            lightcolor=self.PANEL_2, darkcolor=self.PANEL_2,
                            bordercolor=self.LINE)
            style.map(name, background=[("selected", self.PANEL)],
                      foreground=[("selected", self.TEXT)],
                      lightcolor=[("selected", self.PANEL)],
                      darkcolor=[("selected", self.PANEL)],
                      bordercolor=[("selected", self.LINE)])

    def _set_status(self, title, detail, color):
        self.status_var.set(title)
        self.status_detail_var.set(detail)
        self.status_label.configure(text=title)
        self.status_dot.configure(fg=color)

    def _save_password(self, *, clear=False):
        try:
            password = '' if clear else validate_password(self.password_var.get())
            strategy = replace(self.strategy, secondary_password=password)
            save_strategy(strategy)
        except (OSError, ValueError) as exc:
            self._append_log(f'二级密码未保存：{exc}')
            return False
        self.strategy = strategy
        self.password_var.set(password)
        self._append_log('二级密码已使用当前 Windows 账户加密保存。' if password else '已清除已保存的二级密码。')
        return True

    def _set_buttons(self, enabled: bool):
        state = "normal" if enabled else "disabled"
        self.observe_btn.configure(state=state)
        self.solo_btn.configure(state=state)
        if hasattr(self, '_training_solo'):
            self._training_solo.configure(state=state)
        self.start_btn.configure(state=state)
        for widget in (self.password_entry, self.password_save, self.password_clear):
            widget.configure(state=state)

    BP_TIP = ("获取 BP 的经验提示（以结算为准）\n"
              "10:00–17:00：每局需拾取物品。\n"
              "夜间：每 5 局至少 1 局需造成伤害。")

    def _refresh_damage(self):
        if self.controller is None:
            return
        state = self.controller.damage_gate.state
        bp = f'{state.total_bp:,}' if state.bp_matches else '—'
        damage = f'{state.total_damage:,}' if state.damage_matches else '—'
        self.damage_var.set(f'BP {bp}    ·    伤害 {damage}')

    def _recover_settings(self, session, stage):
        try:
            if session.recover_pending():
                self._append_log(f'{stage}：已自动恢复任务前的 PUBG 配置。')
        except Exception as exc:
            # 恢复失败不能阻止打开设置页，也不能阻止正常退出控制台。
            self._append_log(f'{stage}：未自动恢复 PUBG 配置。{exc}')
            self._show_recovery_notice(session.path, str(exc))

    def _start_initialize(self):
        self._recover_settings(AutoGameSession(), '启动检查')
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
                self.controller.yolo_overlay_sink = self._queue_yolo_overlay
                self.controller.yolo_overlay_enabled = self.yolo_overlay_var.get()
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
        self._refresh_damage()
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

    def _toggle_yolo_overlay(self):
        enabled = bool(self.yolo_overlay_var.get())
        if self.controller is not None:
            self.controller.yolo_overlay_enabled = enabled
        if not enabled:
            if self.yolo_overlay is not None:
                self.yolo_overlay.hide()
            self._append_log("YOLO 检测框已关闭。")
        else:
            self._append_log("YOLO 检测框已开启；显示全部类别及置信度 ≥0.05 的候选框（仅游戏窗口前台）。")

    def _queue_yolo_overlay(self, boxes, info):
        # YOLO 在任务线程推理；只把节流后的最新结果交给 Tk 主线程绘制。
        now = time.monotonic()
        if now - self._last_overlay_post < .08 or self.closing:
            return
        self._last_overlay_post = now
        payload = [tuple(row) for row in boxes], dict(info)
        self.events.put(lambda payload=payload: self._render_yolo_overlay(*payload))

    def _render_yolo_overlay(self, boxes, info):
        if (self.closing or not self.yolo_overlay_var.get() or not self.started_at or
                self.controller is None):
            if self.yolo_overlay is not None:
                self.yolo_overlay.hide()
            return
        try:
            if self.yolo_overlay is None:
                self.yolo_overlay = YoloOverlay(self.root)
            names = getattr(getattr(self.controller, 'yolo_model', None), 'names', None)
            self.yolo_overlay.update(boxes, info, self.controller.pubg_hwnd, names=names)
        except Exception as exc:
            self.yolo_overlay_var.set(False)
            self.controller.yolo_overlay_enabled = False
            if self.yolo_overlay is not None:
                self.yolo_overlay.destroy()
                self.yolo_overlay = None
            self._append_log(f"YOLO 叠加层创建失败：{exc}")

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
        if not self.closing:
            self._schedule_tick()
        self._refresh_cue()
        self._refresh_damage()
        if self.started_at:
            seconds = max(0, int(time.time() - self.started_at))
            self.runtime_var.set(time.strftime("%H:%M:%S", time.gmtime(seconds)))
        hwnd = find_pubg_window()
        self.window_var.set(describe_window(hwnd, compact=True))
        if self.started_at and self.controller and not self.stopping:
            if not self.controller.running:
                self.stop_run('任务已结束')
            else:
                paused = self.controller.is_paused
                self.pause_btn.configure(text="继续" if paused else "暂停")
                title = "已暂停" if paused else "运行中"
                hint = getattr(self.controller, 'pause_hint', '') if paused else ''
                self._set_status(title, hint or self.mode_label.cget("text"), self.AMBER if paused else self.CYAN)
        if not self.closing:
            self.root.after(500, self._refresh_runtime)

    def _launch_worker(self, title, target):
        if self.closing or self.started_at or not self.controller or (self.worker and self.worker.is_alive()):
            return
        try:
            password = validate_password(self.password_var.get())
        except ValueError as exc:
            self._set_status("无法启动", str(exc), self.AMBER)
            self._append_log(str(exc))
            return
        self.stopping = False
        self.runtime_var.set("00:00:00")
        try:
            self.controller.ensure_keys_released()
        except Exception as exc:
            self._append_log(f"按键释放失败，已取消启动：{exc}")
            self._set_status("启动失败", "请检查按键释放状态", self.RED)
            return
        # 快捷键也要切换细节页，不能让 F8 沿用 F10 的显示上下文。
        playable = title in ('全自动挂机', '靶场测试')
        if playable:
            mode = 'test' if title == '靶场测试' else 'auto'
            if self.run_mode_var.get() != mode:
                self.run_mode_var.set(mode)
                self._update_selected_mode()
        self.controller.observe_enabled = playable and self.observe_var.get()
        self.controller.solo_enabled = playable and self.solo_var.get()
        self.controller.yolo_overlay_enabled = bool(self.yolo_overlay_var.get())
        self.controller.observe_error = ''
        path_var = getattr(self, '_pubg_path_var', None)
        self._session_path = (path_var.get().strip() or None) if path_var is not None else None
        self._auto_running = title == '全自动挂机'
        self.controller.stop_after_match = False
        self.controller.landing_click = self._auto_running and self.plan.fireEnabled
        self.controller.landing_interval = self.plan.fireIntervalSec
        strategy = self.strategy
        self.controller.strategy = replace(strategy, secondary_password='')
        self.controller.secondary_password = password
        self.controller.password_attempted = False
        if title == "靶场测试":
            self._append_log(
                f'细节设置：靶场测试 · 训练岛目标 {strategy.training_area} · '
                f'背包拾取/换弹/遇敌点射 {"开" if self.controller.solo_enabled else "关"} · 声画提示 {"开" if self.controller.observe_enabled else "关"}')
        elif self._auto_running:
            self._append_log(f'细节设置：{strategy.mode_label} · 人称 {strategy.perspective} · 队伍 {strategy.team_play_mode} · '
                             f'补给{"开" if strategy.daily_supply else "关"} · 补点 {strategy.resource_fallback_mode} · '
                             f'进圈 {strategy.circle_entry_mode}/{strategy.circle_target_mode} · 打伤害 {strategy.damage_mode}')
        if self._auto_running:
            self.controller._daily_done_this_match = False
            self.controller._prestart_done = False
            apply_profile(self.controller, self.points, self.plan.profile)
            self._append_log(f'使用点位：{self.plan.map_name}，共 {len(self.controller.target_points)} 个')
            if self.controller.solo_enabled:
                self._append_log('全自动单排：不执行落地左键，确认进屋后才开包搜索。搜索后没有主武器时按 X 切换为空手。')
        self.controller._monitor_focus = False
        self.controller.running = True
        self.controller.is_paused = False
        self.started_at = time.time()
        self.startup_notice.pack_forget()
        self.mode_label.configure(text=title)
        self._set_status("运行中", title, self.CYAN)
        self.control_actions.grid()
        self.pause_btn.configure(state="normal", text="暂停")
        self.stop_btn.configure(state="normal")
        self._set_buttons(False)
        match_log = None
        if playable:
            area, mode_label = ((self.plan.map_name, strategy.mode_label) if self._auto_running
                                else (strategy.training_area, title))
            match_log = MatchLog(Config.ROOT_DIR / 'logs' / 'matches', area, mode_label)
        self.controller.match_log = match_log
        out = _QueueWriter(self.log_queue, match_log)

        def run_target():
            failed = False
            startup_notice = None
            watch = threading.Event()

            def watch_focus_and_bag():
                while not watch.is_set():
                    try:
                        bot = self.controller
                        if bot._monitor_focus and bot.pubg_hwnd and not bot.is_paused:
                            bot._ground_input_allowed()
                        self.controller.check_landing_bag()
                    except Exception:
                        self.controller.landing_click = self.controller._landing_pending = False
                    time.sleep(0.05)

            watcher = threading.Thread(target=watch_focus_and_bag, daemon=True)
            self._logged_action_error = None
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    watcher.start()
                    target()
            except GameExitRequiredError as exc:
                failed = True
                startup_notice = str(exc)
                if exc is not self._logged_action_error:
                    out.write(startup_notice)
            except ProfileRecoveryError as exc:
                failed = True
                if exc is not self._logged_action_error:
                    out.write(str(exc))
                self.events.put(lambda path=self._session_path, msg=str(exc): self._show_recovery_notice(path, msg))
            except Exception as exc:
                failed = True
                if exc is not self._logged_action_error:
                    # 清理异常的上下文可能包含已输出的任务异常。
                    out.write(traceback.format_exc(chain=self._logged_action_error is None))
            finally:
                del self._logged_action_error
                watch.set()
                self.controller.match_log = None
                self.controller.secondary_password = ''
                self.controller.request_stop()
                from core.screen_ocr import close_ocr
                with contextlib.suppress(OSError):
                    close_ocr()
                if title == "全自动挂机":
                    with contextlib.suppress(Exception):
                        self.controller.toggle_desktop_icons(show=True)
                if not self.closing:
                    self.events.put(lambda: self._run_finished(failed, startup_notice))

        self.worker = threading.Thread(target=run_target, daemon=False)
        self.worker.start()

    def _auto_mode_detail(self):
        return f"自动切换至{self.strategy.mode_label}，再匹配、跳伞和寻点"

    def _training_mode_detail(self):
        return f"自动进入训练岛 · {self.strategy.training_area}"

    def _update_selected_mode(self):
        if self.run_mode_var.get() == "test":
            self.home_mode_title.set("靶场测试")
            self.home_mode_detail.set(self._training_mode_detail())
        else:
            self.home_mode_title.set("全自动挂机")
            self.home_mode_detail.set(self._auto_mode_detail())
        self._sync_detail_context()
        if self.controller is not None:
            self._set_buttons(not self.started_at and not self.stopping)

    def start_selected(self):
        if self.run_mode_var.get() == "test":
            self.start_test()
        else:
            self.start_auto()

    def start_auto(self):
        if self.controller and not profiles(self.points).get(self.plan.profile):
            self._append_log(f'无法启动：{self.plan.map_name} 没有可用点位，请选择其他地图。')
            self._set_status('缺少地图点位', '请到任务计划中选择有点位的地图', self.AMBER)
            return
        self._launch_worker("全自动挂机", self._run_auto_session)

    def _run_auto_session(self):
        bot = self.controller
        if not bot.running:
            return

        self._run_game_session(bot.run)

    @staticmethod
    def _confirm_game_exit():
        # 仅让原生确认框置顶，不操作 Tk；关闭控制台期间也无需等待主线程处理事件。
        import win32con
        flags = (win32con.MB_OKCANCEL | win32con.MB_ICONWARNING | win32con.MB_DEFBUTTON2
                 | win32con.MB_TOPMOST | win32con.MB_SETFOREGROUND)
        result = ctypes.windll.user32.MessageBoxW(
            None, '任务已停止。是否退出本次任务启动的 PUBG？\n\n'
                  '确定：请求关闭游戏，退出后恢复原配置。\n'
                  '取消：保持游戏运行，保留配置备份。',
            '确认退出 PUBG', flags)
        return result == win32con.IDOK

    def _run_game_session(self, action, *, training=False):
        bot = self.controller
        if not bot.running:
            return
        path = getattr(self, '_session_path', None)
        session = AutoGameSession(path) if path else AutoGameSession()
        session.confirm_exit = self._confirm_game_exit
        session.begin()
        if getattr(self, '_recovery_path', None) is not None:
            self.events.put(lambda path=session.path: self._clear_recovery_notice(path))
        if getattr(self, '_pending_restores', None):
            self._pending_restores.pop(session.path, None)
        bot.game_session = session
        match_log = getattr(bot, 'match_log', None)
        end_reason = '靶场测试结束' if training else '任务停止，未返回大厅'
        try:
            if bot.running:
                if training and match_log is not None:
                    match_log.begin('启动靶场测试')
                action()
        except Exception as exc:
            # finish 可能等待退出确认；先通过当前重定向流记录原始堆栈。
            end_reason = f'异常中断（{type(exc).__name__}）'
            sys.stderr.write(traceback.format_exc())
            if hasattr(self, '_logged_action_error'):
                self._logged_action_error = exc
            raise
        finally:
            bot.game_session = None
            try:
                try:
                    bot.request_stop()
                finally:
                    if match_log is not None:
                        match_log.finish(end_reason)
            finally:
                try:
                    session.finish()
                except ProfileRecoveryError as exc:
                    # 退出控制台时只重查备份，不再次请求关闭游戏。
                    self._pending_restores[session.path] = session
                    if not isinstance(exc, GameExitCancelled):
                        raise
                    # 取消退出不是任务故障，也不能掩盖原任务抛出的异常。
                    print(str(exc))
                    self.events.put(lambda path=session.path, msg=str(exc): self._show_recovery_notice(path, msg))

    def _poll_hotkeys(self):
        # Tk 主线程处理按下沿：按住不重复触发，初始化和收尾期间不能启动新任务。
        if self.closing:
            return
        self.root.after(40, self._poll_hotkeys)
        if self._plan_window is not None and self.main_tabs.select() == str(self.plan_page):
            return
        self._poll_f8()
        self._poll_f10()

    def _poll_f10(self):
        user32 = ctypes.windll.user32
        f10 = bool(user32.GetAsyncKeyState(0x79) & 0x8000)
        auto = f10 and not self._f10_down
        self._f10_down = f10
        if not auto or not self.controller:
            return
        if self.started_at or self.stopping:
            return
        if self.auto_btn.cget('state') != 'normal':
            return
        hwnd = find_pubg_window()
        if self.root.focus_displayof() is not None or (hwnd and user32.GetForegroundWindow() == hwnd):
            self.start_auto()

    def _poll_f8(self):
        user32 = ctypes.windll.user32
        down = bool(user32.GetAsyncKeyState(0x77) & 0x8000)
        pressed, self._f8_down = down and not self._f8_down, down
        if not pressed:
            return
        if self.started_at or self.stopping:
            return
        if self.test_btn.cget('state') != 'normal':
            return
        hwnd = find_pubg_window()
        if self.root.focus_displayof() is not None or (hwnd and user32.GetForegroundWindow() == hwnd):
            self.start_test()
        else:
            self._append_log('F8 未启动：请先切到控制台或 PUBG 窗口。')

    def start_test(self):
        def target():
            if not self.controller.running:
                return
            bot = self.controller
            if bot.bring_pubg_to_front():
                bot.game_session.attach(bot.pubg_hwnd)
            elif not bot._launch_or_wait_for_pubg(window_only=True):
                return
            if not bot.running or not bot.enter_training():
                return
            print('靶场：已进入训练岛，开始检查训练地图。')
            if not bot.running:
                return
            if not bot.prepare_training_map():
                print('靶场：地图阶段未完成，不进入地面流程。')
                return
            if bot.running and bot.prepare_training_view():
                print('靶场：首次地图检查结束，开始地面测试。')
                bot.start_auto_run(training=True)
        self._launch_worker("靶场测试", lambda: self._run_game_session(target, training=True))

    def toggle_pause(self):
        if self.controller:
            self.controller.toggle_pause()
            paused = self.controller.is_paused
            self.pause_btn.configure(text="继续" if paused else "暂停")
            action = "继续" if paused else "暂停"
            self._set_status("已暂停" if paused else "运行中", f"HOME {action} · 点击停止按钮结束任务",
                             self.AMBER if paused else self.CYAN)

    def stop_run(self, reason='点击停止'):
        self.stopping = True
        self._set_buttons(False)
        self.pause_btn.configure(state="disabled")
        self.stop_btn.configure(state="disabled")
        if self.controller:
            if self.controller.running:
                print(f'停止任务：{reason}。')
            self.controller.request_stop()
            self._set_status("正在停止", "等待 PUBG 退出并恢复设置" if getattr(self.controller, "game_session", None) else "等待当前动作安全释放", self.AMBER)

    def _run_finished(self, failed=False, startup_notice=None):
        if self.yolo_overlay is not None:
            self.yolo_overlay.hide()
        self.stopping = False
        self.started_at = 0
        self._auto_running = False
        self._stop_deadline = None
        self._update_plan_hint()
        self.pause_btn.configure(state="disabled", text="暂停")
        self.stop_btn.configure(state="disabled")
        self.control_actions.grid_remove()
        self._set_buttons(bool(self.controller))
        if not self.closing:
            self._refresh_damage()
            if startup_notice:
                self.startup_notice.configure(text=f'⚠  {startup_notice}')
                self.startup_notice.pack(before=self.main_tabs, fill='x', padx=24, pady=(0, 8))
                self._set_status("未启动", "请完全退出 PUBG 后重试", self.AMBER)
            elif failed:
                self._set_status("任务失败", "请查看下方日志", self.RED)
            else:
                self._set_status("已停止", "可以再次选择运行模式", self.MUTED)
            self.mode_label.configure(text="尚未选择运行模式")

    def close(self):
        if self.closing:
            return
        self.closing = True
        if self.started_at:
            self.stop_run('关闭控制台')
        self._set_buttons(False)
        self._finish_close()

    def _finish_close(self):
        if self.worker and self.worker.is_alive():
            self._set_status("正在退出", "正在等待当前任务结束", self.AMBER)
            self.root.after(100, self._finish_close)
            return
        for session in self._pending_restores.values():
            self._recover_settings(session, '退出检查')
        self._pending_restores.clear()
        if self.yolo_overlay is not None:
            with contextlib.suppress(Exception):
                self.yolo_overlay.destroy()
            self.yolo_overlay = None
        if self.controller:
            with contextlib.suppress(Exception):
                self.controller._hotkey_stop.set()
            self.controller._endgame_pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def create_root():
    """Retry only transient Tcl/Tk script loading failures, before creating app state."""
    try:
        return tk.Tk()
    except tk.TclError as exc:
        reason = str(exc).casefold()
        if not any(marker in reason for marker in ("can't find a usable init.tcl", "can't find a usable tk.tcl",
                                                   "couldn't read file")) or '.tcl' not in reason:
            raise
    # Release any partially initialized interpreter before one fresh attempt.
    import gc
    gc.collect()
    time.sleep(0.1)
    return tk.Tk()


_DASHBOARD_MUTEX = r"Local\PubgBpBotDashboard"


def main():
    import win32api
    import win32event
    import winerror

    # Hold the named object from before Tk initialization through window shutdown.
    handle = win32event.CreateMutex(None, False, _DASHBOARD_MUTEX)
    try:
        if win32api.GetLastError() == winerror.ERROR_ALREADY_EXISTS:
            return
        _run_dashboard()
    finally:
        handle.Close()


def _run_dashboard():
    try:
        root = create_root()
    except tk.TclError as exc:
        # A Tk messagebox would try to create the same unavailable interpreter again.
        ctypes.windll.user32.MessageBoxW(None, f"无法初始化 Tcl/Tk，请检查 Python 的 Tcl/Tk 安装。\n{exc}",
                                        "控制台启动失败", 0x10)
        raise
    try:
        DashboardApp(root)
        root.mainloop()
    except Exception:
        messagebox.showerror("启动失败", traceback.format_exc())
        root.destroy()


if __name__ == "__main__":
    main()

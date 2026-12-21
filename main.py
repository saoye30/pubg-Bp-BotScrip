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
from core.pubg_settings import apply_settings as apply_pubg_settings, game_running, locate_settings, read_values as read_pubg_values
from core.strategy import (CIRCLE_ENTRY_MODE_OPTIONS, CIRCLE_TARGET_MODE_OPTIONS,
                            JUMP_MODE_LABELS, KEEP_ITEMS_OPTIONS, NO_EXPERIENCE_POINT_OPTIONS,
                            PERSPECTIVE_OPTIONS, PICKUP_MODE_OPTIONS, REGION_OPTIONS,
                            TEAM_PLAY_MODE_OPTIONS, LOOK_AT_SKY_OPTIONS, StrategySettings,
                            load_strategy, save_strategy)
from core.task_plan import (BEIJING, MAP_CODES, REFERENCE, TaskPlan, apply_profile,
                            load_plan, preview, profiles, read_template, save_plan)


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
            self.log_queue.put(f'任务配置读取失败，定时已关闭，使用内置点位：{exc}')
        if not self.points:
            self.log_queue.put('未找到有效的 BP 模板点位；自动寻点不可用，请检查本地模板资源。')
        self._update_plan_hint()

        self.status_var = tk.StringVar(value="准备中")
        self.status_detail_var = tk.StringVar(value="正在加载控制器与视觉资源")
        self.model_var = tk.StringVar(value="YOLO 模型 · 检测中")
        self.gpu_var = tk.StringVar(value="推理设备 · 检测中")
        self.window_var = tk.StringVar(value="游戏窗口 · 未连接")
        self.runtime_var = tk.StringVar(value="00:00:00")
        self.run_mode_var = tk.StringVar(value="auto")
        self.home_mode_title = tk.StringVar(value="全自动挂机")
        self.home_mode_detail = tk.StringVar(value="自动启动游戏、匹配、跳伞和地面寻点")
        self.observe_var = tk.BooleanVar(value=True)
        self.solo_var = tk.BooleanVar(value=True)
        self.cue_var = tk.StringVar(value='')
        self._last_cue_log = 0.0
        self.damage_var = tk.StringVar(value="—  /  —  /  —  /  —  /  —")
        self.damage_hint = tk.StringVar(value="每 5 局至少 1 局有伤害 · ? 未识别")
        self.strategy = load_strategy()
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
        self._label(controls, "F10 全自动 · F8 靶场 · 运行后可暂停或停止", 9, self.MUTED, wraplength=300, justify="left").grid(row=1, column=0, sticky="w", padx=18, pady=(0, 12))
        self.control_actions = tk.Frame(controls, bg=self.PANEL)
        self.control_actions.grid(row=0, column=1, rowspan=2, sticky="e", padx=8, pady=8)
        self.pause_btn = self._button(self.control_actions, "暂停", self.toggle_pause)
        self.pause_btn.pack(side="left", padx=4)
        self.stop_btn = self._button(self.control_actions, "停止 · END", self.stop_run, danger=True)
        self.stop_btn.pack(side="left", padx=4)
        for button in (self.pause_btn, self.stop_btn):
            button.configure(padx=10, font=self._font(9, 'bold'), state="disabled")
        self.control_actions.grid_remove()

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
        self._label(tip, "本组伤害 · 按对局顺序", 10, self.TEXT, "bold").pack(anchor="w", padx=14, pady=(10, 3))
        self._label(tip, textvariable=self.damage_var, size=10, color=self.CYAN, weight="bold").pack(anchor="w", padx=14)
        self._label(tip, textvariable=self.damage_hint, size=9, color=self.MUTED).pack(anchor="w", padx=14, pady=3)
        self.review_btn = self._button(tip, "复核结算 · 4 秒后读取", self.review_damage)
        self.review_btn.configure(pady=5)
        self.review_btn.pack(fill="x", padx=14, pady=(2, 8))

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

    def _build_details_page(self):
        page = self.details_page
        s = self.strategy
        self._label(page, "细节设置", 18, self.TEXT, "bold").pack(anchor="w", padx=22, pady=(18, 3))
        self._label(page, "与原版引擎一致的选项与规则：模式三选一互斥；空包补点优先于强制补点；仅普通+未组队可自选队伍；"
                          "高级版经验模式固定一阶段反跑。保存后下次启动生效。", 9, self.MUTED,
                    wraplength=860, justify="left").pack(anchor="w", padx=22, pady=(0, 12))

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

        # ---------- 模式开关 ----------
        modes = self._frame(page, self.PANEL)
        modes.pack(fill="x", padx=18, pady=6)
        self._label(modes, "模式开关", 12, self.TEXT, "bold").pack(anchor="w", padx=16, pady=(12, 4))
        mode_toggles = tk.Frame(modes, bg=self.PANEL)
        mode_toggles.pack(anchor="w", padx=12, pady=(0, 8))
        for field, title in (("arcade_mode", "街机模式"), ("competitive_mode", "竞技模式"), ("normal_mode", "普通模式")):
            var = tk.BooleanVar(value=getattr(s, field))
            self._detail_vars[field] = var
            tk.Checkbutton(mode_toggles, text=title, variable=var, command=self._sync_detail_modes,
                           font=self._font(10), bg=self.PANEL, fg=self.TEXT, activebackground=self.PANEL,
                           selectcolor=self.PANEL_3, activeforeground=self.TEXT).pack(side="left", padx=8, pady=6)
        self._label(modes, "街机模式可独立开启（选择街机后其它模式自动关闭）；竞技/街机固定单四，仅普通模式可自选队伍。",
                    8, self.MUTED, wraplength=820, justify="left").pack(anchor="w", padx=16, pady=(0, 10))

        # ---------- 高级功能 ----------
        adv = self._frame(page, self.PANEL)
        adv.pack(fill="x", padx=18, pady=6)
        self._label(adv, "高级功能", 12, self.TEXT, "bold").pack(anchor="w", padx=16, pady=(12, 4))
        adv_row = tk.Frame(adv, bg=self.PANEL)
        adv_row.pack(anchor="w", padx=12, pady=(0, 4))
        for field, title in (("daily_supply", "每日补给领取"), ("empty_inventory_fallback", "空包补点"),
                             ("force_resource_fallback", "强制补点"), ("team_mode", "组队"),
                             ("team_is_leader", "我是队长"), ("circle_loop", "自动跑圈"),
                             ("resource_walk", "资源点连走")):
            var = tk.BooleanVar(value=getattr(s, field))
            self._detail_vars[field] = var
            tk.Checkbutton(adv_row, text=title, variable=var, command=self._sync_detail_toggles,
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
        self._label(adv, "空包补点与强制补点互斥；同时开启时以空包补点为准。组队当前只支持双人，我是队长关闭时走队员流程。"
                          "自动跑圈只使用进圈方式/进圈标点；阶段识别缺失时反跑会等待，不盲跑。"
                          "资源点连走需单独开启，开启后空包/强制补点才会在大地图标出下一个点位。",
                    8, self.MUTED, wraplength=860, justify="left").pack(anchor="w", padx=16, pady=(0, 10))

        # ---------- 地图与策略 ----------
        strat = self._frame(page, self.PANEL)
        strat.pack(fill="x", padx=18, pady=6)
        self._label(strat, "地图与策略", 12, self.TEXT, "bold").pack(anchor="w", padx=16, pady=(12, 4))
        grid = tk.Frame(strat, bg=self.PANEL)
        grid.pack(anchor="w", padx=12, pady=(0, 6))
        rows = (
            ("region", "区服选择", list(REGION_OPTIONS)),
            ("map_name", "普通模式地图", [n for n in MAP_CODES] + (["萨诺"] if "萨诺" not in MAP_CODES else [])),
            ("perspective", "人称选择", list(PERSPECTIVE_OPTIONS)),
            ("look_at_sky", "抬头看天", list(LOOK_AT_SKY_OPTIONS)),
            ("jump_mode", "跳伞模式", [JUMP_MODE_LABELS[k] for k in JUMP_MODE_LABELS]),
            ("team_play_mode", "队伍选择", list(TEAM_PLAY_MODE_OPTIONS)),
            ("pickup_mode", "拾取模式", list(PICKUP_MODE_OPTIONS)),
            ("no_experience_point_action", "没有经验点位时", list(NO_EXPERIENCE_POINT_OPTIONS)),
            ("keep_items_mode", "保留物品", list(KEEP_ITEMS_OPTIONS)),
            ("damage_mode", "打伤害", list(LOOK_AT_SKY_OPTIONS)),
            ("circle_entry_mode", "进圈方式", list(CIRCLE_ENTRY_MODE_OPTIONS)),
            ("circle_target_mode", "进圈标点", list(CIRCLE_TARGET_MODE_OPTIONS)),
        )
        for i, (field, title, options) in enumerate(rows):
            col = (i % 2) * 2
            row = i // 2
            self._label(grid, title, 9, self.MUTED).grid(row=row, column=col, sticky="w", padx=(6, 8), pady=5)
            if field == "jump_mode":
                current = JUMP_MODE_LABELS.get(s.jump_mode, JUMP_MODE_LABELS["normal"])
            else:
                current = getattr(s, field)
            var = tk.StringVar(value=current)
            self._detail_vars[field] = var
            combo = ttk.Combobox(grid, textvariable=var, state="readonly", values=options, width=16,
                                 font=self._font(9))
            combo.grid(row=row, column=col + 1, sticky="w", padx=(0, 16), pady=4)
        pwd_row = tk.Frame(strat, bg=self.PANEL)
        pwd_row.pack(anchor="w", padx=16, pady=(2, 4))
        self._label(pwd_row, "二级密码", 9, self.MUTED).pack(side="left")
        pwd_var = tk.StringVar(value=s.secondary_password)
        self._detail_vars["secondary_password"] = pwd_var
        tk.Entry(pwd_row, textvariable=pwd_var, width=12, show="*", justify="center", font=self._font(10, "bold"),
                 bg=self.PANEL_2, fg=self.TEXT, insertbackground=self.TEXT, relief="flat",
                 bd=0).pack(side="left", padx=8, ipady=3)
        self._label(pwd_row, "最多 12 位、不含空白；留空则不自动输入", 8, self.MUTED).pack(side="left")

        actions = tk.Frame(page, bg=self.BG)
        actions.pack(fill="x", padx=18, pady=(6, 16))
        self._button(actions, "保存细节设置", self.save_details, accent=True).pack(side="left", padx=2)
        self._button(actions, "恢复默认", self._reset_details).pack(side="left", padx=8)
        self._detail_status = self._label(actions, "", 9, self.MUTED)
        self._detail_status.pack(side="left", padx=10)
        self._sync_detail_toggles()

    def _sync_detail_modes(self):
        """三个模式互斥：开启一个自动关掉其它。"""
        vars_ = self._detail_vars
        changed = None
        for field in ("arcade_mode", "competitive_mode", "normal_mode"):
            if vars_[field].get():
                changed = field
        if changed is None:
            changed = "normal_mode"
        for field in ("arcade_mode", "competitive_mode", "normal_mode"):
            vars_[field].set(field == changed)
        self._sync_detail_toggles()

    def _sync_detail_toggles(self):
        """空包/强制互斥提示、队伍下拉解锁状态。"""
        vars_ = self._detail_vars
        if vars_.get("empty_inventory_fallback") and vars_.get("force_resource_fallback"):
            vars_["force_resource_fallback"].set(False)
        if not vars_.get("team_mode"):
            vars_["team_is_leader"].set(False)
        locked = bool(vars_.get("competitive_mode") and vars_["competitive_mode"].get()) or bool(
            vars_.get("arcade_mode") and vars_["arcade_mode"].get())
        if locked and "team_play_mode" in vars_:
            vars_["team_play_mode"].set("单四模式")

    def _collect_details(self):
        vars_ = self._detail_vars
        data = {field: vars_[field].get() for field in vars_ if field in StrategySettings.__dataclass_fields__}
        # 下拉里「跳伞模式」显示中文，存英文枚举
        label_to_mode = {v: k for k, v in JUMP_MODE_LABELS.items()}
        if data.get("jump_mode") in label_to_mode:
            data["jump_mode"] = label_to_mode[data["jump_mode"]]
        return StrategySettings(**data).validate()

    def save_details(self):
        try:
            settings = self._collect_details()
            save_strategy(settings)
        except (OSError, ValueError) as exc:
            if self._detail_status is not None:
                self._detail_status.configure(text=f"保存失败：{exc}", fg=self.RED)
            return False
        self.strategy = settings
        if self._detail_status is not None:
            self._detail_status.configure(text="已保存；下次启动任务生效。", fg=self.GREEN)
        self._append_log(f"细节设置已保存：{settings.mode_label} · 补给{'开' if settings.daily_supply else '关'} · "
                         f"补点={'空包' if settings.empty_inventory_fallback else ('强制' if settings.force_resource_fallback else '关')} · "
                         f"队伍 {settings.team_play_mode} · 进圈 {settings.circle_entry_mode}/{settings.circle_target_mode}")
        return True

    def _reset_details(self):
        defaults = StrategySettings()
        for field, var in self._detail_vars.items():
            value = getattr(defaults, field, None)
            if field == "jump_mode":
                value = JUMP_MODE_LABELS[value]
            if value is not None:
                var.set(value)
        if self._detail_status is not None:
            self._detail_status.configure(text="已填回默认值，点击「保存细节设置」后生效。", fg=self.AMBER)

    def open_stats(self):
        if not self._stats_built:
            page = self.stats_page
            for col in range(3):
                page.columnconfigure(col, weight=1, uniform="stats")
            self._label(page, "数据总览", 18, self.TEXT, "bold").grid(row=0, column=0, columnspan=3, sticky="w", padx=22, pady=(18, 3))
            self._label(page, "只展示本程序实际采集的数据；暂未接入的统计不会用 0 代替。", 9, self.MUTED).grid(row=1, column=0, columnspan=3, sticky="w", padx=22, pady=(0, 14))
            self._stats_values = []
            for i, (title, color) in enumerate((("运行时间", self.BLUE), ("累计对局", self.CYAN), ("累计 BP", self.AMBER))):
                card = self._frame(page, self.PANEL)
                card.grid(row=2, column=i, sticky="nsew", padx=8, pady=7, ipady=12)
                self._label(card, title, 10, self.MUTED, "bold").pack(pady=(9, 5))
                value = tk.StringVar(value="")
                self._label(card, textvariable=value, size=20, color=color, weight="bold").pack(pady=(0, 9))
                self._stats_values.append(value)
            self._label(page, "BP 结算采集尚未接入；经验功能已按要求移除。", 9, self.MUTED).grid(row=3, column=0, columnspan=3, sticky="w", padx=22, pady=10)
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
        self._stats_values[1].set(str(getattr(state, 'total_matches', 0)))
        self._stats_values[2].set("未采集")
        self.root.after(1000, self._refresh_stats_page)

    def open_settings(self):
        if not self._settings_built:
            page = self.settings_page
            head = tk.Frame(page, bg=self.BG)
            head.pack(fill="x", padx=22, pady=(16, 9))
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
            style = ttk.Style(self.root)
            style.configure("Inner.TNotebook", background=self.BG, borderwidth=0)
            style.configure("Inner.TNotebook.Tab", background=self.PANEL_2, foreground=self.MUTED, padding=(14, 8), font=self._font(9, "bold"))
            style.map("Inner.TNotebook.Tab", background=[("selected", self.BLUE)], foreground=[("selected", "#06101d")])
            tabs = self.settings_tabs = ttk.Notebook(page, style="Inner.TNotebook")
            tabs.pack(fill="both", expand=True, padx=18, pady=(0, 18))
            self.hotkeys_page = tk.Frame(tabs, bg=self.BG)
            env = tk.Frame(tabs, bg=self.BG)
            pubg = tk.Frame(tabs, bg=self.BG)
            tabs.add(self.hotkeys_page, text="快捷键")
            tabs.add(env, text="环境检测")
            tabs.add(pubg, text="PUBG 配置")
            self._build_hotkeys_page(self.hotkeys_page)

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
                env_text.set("\n".join((f"Python：{__import__('sys').version.split()[0]}", f"检测模型：{model_status} · {model}", f"图像资源：{image_count} 个文件 · {image_dir}", f"BP 模板点位：{len(self.points)} 个", f"PUBG：{running}", f"推理设备：{self.gpu_var.get()}")))
            self._button(env, "开始检测", check_environment, accent=True).grid(row=2, column=0, sticky="w", padx=18, pady=14)

            path_var = tk.StringVar()
            fps_var = tk.StringVar(value="60")
            scale_var = tk.StringVar(value="100")
            result_var = tk.StringVar(value="设置会在点击应用后写入；PUBG 运行时会拒绝修改并保留备份。")
            def load_config():
                try:
                    path = locate_settings(path_var.get() or None)
                    if not path:
                        result_var.set("未找到 GameUserSettings.ini，请选择配置文件。")
                        return
                    path_var.set(str(path))
                    values = read_pubg_values(path)
                    fps_var.set(str(round(float(values.get('InGameCustomFrameRateLimit', '60')))))
                    scale_var.set(str(round(float(values.get('ScreenScale', '100')))))
                    result_var.set("已读取当前配置（只读）。")
                except (OSError, ValueError) as exc:
                    result_var.set(f"读取失败：{exc}")
            def browse_config():
                selected = filedialog.askopenfilename(parent=self.root, title="选择 PUBG GameUserSettings.ini", filetypes=(("INI 配置", "GameUserSettings.ini"), ("所有文件", "*.*")))
                if selected:
                    path_var.set(selected)
                    load_config()
            pubg.columnconfigure(1, weight=1)
            self._label(pubg, "配置文件", 10, self.MUTED).grid(row=0, column=0, sticky="w", padx=16, pady=10)
            tk.Entry(pubg, textvariable=path_var, font=self._font(9), bg=self.PANEL_2, fg=self.TEXT, insertbackground=self.TEXT, relief="flat").grid(row=0, column=1, sticky="ew", padx=8, pady=10)
            self._button(pubg, "选择", browse_config).grid(row=0, column=2, padx=8, pady=10)
            self._label(pubg, "游戏帧数 FPS", 10, self.MUTED).grid(row=1, column=0, sticky="w", padx=16, pady=10)
            tk.Spinbox(pubg, from_=30, to=360, increment=1, textvariable=fps_var, width=8, font=self._font(10)).grid(row=1, column=1, sticky="w", padx=8, pady=10)
            self._label(pubg, "渲染比例 %", 10, self.MUTED).grid(row=2, column=0, sticky="w", padx=16, pady=10)
            tk.Spinbox(pubg, from_=50, to=200, increment=5, textvariable=scale_var, width=8, font=self._font(10)).grid(row=2, column=1, sticky="w", padx=8, pady=10)
            def apply_config(preset=None):
                try:
                    path = locate_settings(path_var.get() or None)
                    if not path:
                        raise FileNotFoundError("找不到有效的 PUBG 配置文件。")
                    backup = apply_pubg_settings(path, fps=int(fps_var.get()), scale=int(scale_var.get()), preset=preset)
                    result_var.set(f"已应用；原始备份：{backup}")
                except Exception as exc:
                    messagebox.showerror("无法应用 PUBG 配置", str(exc), parent=self.root)
            buttons = tk.Frame(pubg, bg=self.BG)
            buttons.grid(row=3, column=0, columnspan=3, sticky="w", padx=12, pady=12)
            self._button(buttons, "读取当前", load_config).pack(side="left", padx=4)
            self._button(buttons, "应用参数", apply_config, accent=True).pack(side="left", padx=4)
            self._button(buttons, "1080p 无边框模板", lambda: apply_config("1080p_borderless")).pack(side="left", padx=4)
            self._button(buttons, "2K+ 屏幕模板", lambda: apply_config("1080p_windowed")).pack(side="left", padx=4)
            self._label(pubg, textvariable=result_var, size=9, color=self.MUTED, wraplength=760, justify="left").grid(row=4, column=0, columnspan=3, sticky="w", padx=18, pady=8)
            load_config()
            self._settings_built = True
        self.main_tabs.select(self.settings_page)

    def _build_hotkeys_page(self, page):
        from core import keybinds
        current = self._keybinds_current()
        self._keybinds_vars = {}
        self._label(page, "设置游戏内对应按键，保存后立即生效。", 9, self.MUTED).grid(row=0, column=0, columnspan=4, sticky="w", padx=18, pady=12)
        per_col = (len(keybinds.ACTIONS) + 1) // 2
        for i, (name, label, default) in enumerate(keybinds.ACTIONS):
            col = (i // per_col) * 2
            row = i % per_col + 1
            self._label(page, label, 9, self.TEXT).grid(row=row, column=col, sticky="w", padx=(18, 8), pady=6)
            var = tk.StringVar(value=current.get(name, default))
            self._keybinds_vars[name] = var
            tk.Entry(page, textvariable=var, width=10, fg=self.CYAN, bg=self.PANEL_3, insertbackground=self.CYAN, relief="flat", justify="center", font=("Consolas", 10, "bold")).grid(row=row, column=col+1, sticky="w", padx=(0, 14), pady=6, ipady=3)
        self._keybinds_status = self._label(page, "", 9, self.MUTED)
        self._keybinds_status.grid(row=per_col+2, column=0, columnspan=4, sticky="w", padx=18, pady=5)
        footer = tk.Frame(page, bg=self.BG)
        footer.grid(row=per_col+3, column=0, columnspan=4, sticky="w", padx=14, pady=8)
        self._button(footer, "恢复默认", self._reset_keybinds_entries).pack(side="left", padx=4)
        self._button(footer, "保存并应用", self.save_keybinds, accent=True).pack(side="left", padx=4)
        self._label(page, "可填 w a s d、shift、space、f1~f12、方向键等。", 8, self.MUTED).grid(row=per_col+4, column=0, columnspan=4, sticky="w", padx=18, pady=4)

    # ------------------------------------------------------------------
    # 键位设置窗口
    # ------------------------------------------------------------------
    def _keybinds_current(self):
        from core import keybinds
        if self.controller is not None and getattr(self.controller, 'keybinds', None):
            return dict(self.controller.keybinds)
        return keybinds.load()

    def _update_plan_hint(self):
        p = self.plan
        count = len(profiles(getattr(self, 'points', [] )).get(p.profile, []))
        clock = f'北京时间 {p.start} 开 · {p.stop} 停' if p.enabled else '定时关闭'
        self.plan_hint.set(f'{p.profile}  |  {count} 个 BP 点位  |  {clock}' + ('  |  落地左键' if p.fireEnabled else ''))

    def open_plan(self):
        from PIL import ImageTk
        if self._plan_window is not None:
            self.main_tabs.select(self.plan_page)
            return
        win = self._plan_window = self.plan_page
        self.main_tabs.select(self.plan_page)
        win.columnconfigure(0, weight=1)
        win.rowconfigure(1, weight=1)

        points = self.points
        groups = profiles(points)
        profile = tk.StringVar(win, self.plan.profile)
        enabled = tk.BooleanVar(win, self.plan.enabled)
        fire = tk.BooleanVar(win, self.plan.fireEnabled)
        start, stop, grace, interval = [tk.StringVar(win, str(v)) for v in
                                      (self.plan.start, self.plan.stop, self.plan.graceMinutes, self.plan.fireIntervalSec)]

        header = tk.Frame(win, bg=self.PANEL_2, padx=20, pady=14)
        header.grid(row=0, column=0, sticky='ew', padx=16, pady=(16, 10))
        self._label(header, 'BP 点位控制', 15, self.TEXT, 'bold').pack(anchor='w')
        self._label(header, '只运行 BP 点位 · 地图需在游戏内手动选择 · 设置保存后生效', 9, self.MUTED).pack(anchor='w', pady=(3, 0))

        content = tk.Frame(win, bg=self.BG)
        content.grid(row=1, column=0, sticky='nsew', padx=16)
        content.columnconfigure(0, weight=11, uniform='settings')
        content.columnconfigure(1, weight=10, uniform='settings')
        content.rowconfigure(0, weight=1)
        map_card = self._frame(content, self.PANEL)
        map_card.grid(row=0, column=0, sticky='nsew', padx=(0, 6))
        map_card.columnconfigure(0, weight=1)
        self._label(map_card, '地图 / BP 点位组', 11, self.TEXT, 'bold').grid(row=0, column=0, sticky='w', padx=16, pady=(14, 4))
        picker = ttk.Combobox(map_card, textvariable=profile, state='readonly', values=sorted(groups), font=self._font(10))
        picker.grid(row=1, column=0, sticky='ew', padx=16, pady=(3, 10))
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
        actions = tk.Frame(win, bg=self.BG)
        actions.grid(row=2, column=0, sticky='ew', padx=16, pady=(8, 14))
        actions.columnconfigure(0, weight=1)

        def render(*_):
            name = profile.get()
            targets = groups[name]
            code = MAP_CODES.get(name.split(' · ')[0])
            missing = code and [suffix for suffix in ('ai', 'guo')
                                if not (REFERENCE/'client_files'/'images'/f'{code}-{suffix}.bmp').is_file()]
            try:
                image = preview(name, targets)
            except OSError as exc:
                canvas.configure(image='', text=f'地图预览读取失败：{exc}', wraplength=340)
            else:
                canvas.image = ImageTk.PhotoImage(image, master=win)
                canvas.configure(image=canvas.image, text='')
            code = code or '内置'
            if not targets:
                summary = '该地图模板没有 BP 点位，选择后不会执行寻点。'
            else:
                summary = f'{code}  ·  {len(targets)} 个 BP 点位'
            if missing:
                summary += f'  ·  缺少 {", ".join(missing)} 图层，显示网格预览'
            caption.configure(text=summary)

        picker.bind('<<ComboboxSelected>>', render)
        render()

        def close():
            self.main_tabs.select(self.home_page)

        def reload_template():
            nonlocal points, groups
            try:
                defaults, imported = read_template()
            except (OSError, ValueError, TypeError, KeyError) as exc:
                note.configure(text=f'模板读取失败：{exc}')
                return
            points, groups = imported, profiles(imported)
            picker.configure(values=sorted(groups))
            if profile.get() not in groups:
                profile.set(defaults.profile)
            for var, value in ((start, defaults.start), (stop, defaults.stop), (grace, defaults.graceMinutes),
                               (interval, defaults.fireIntervalSec)):
                var.set(str(value))
            render()
            note.configure(text=f'已校验模板并载入 {sum(map(len, groups.values()))} 个 BP 点位。')

        def save():
            try:
                plan = replace(self.plan, enabled=enabled.get(), profile=profile.get(), start=start.get().strip(),
                               stop=stop.get().strip(), graceMinutes=int(grace.get()), fireEnabled=fire.get(),
                               fireIntervalSec=float(interval.get()))
                save_plan(plan, points)
            except (OSError, ValueError) as exc:
                note.configure(text=f'保存失败：{exc}')
                return
            self.plan, self.points = plan, points
            self._previous_tick = None
            self._update_plan_hint()
            self._append_log(f'任务设置已保存：{self.plan_hint.get()}')
            note.configure(text='设置已保存并立即生效。', fg=self.GREEN)

        self._button(actions, '重新载入模板', reload_template).grid(row=0, column=1, padx=(0, 8))
        self._button(actions, '返回控制台', close).grid(row=0, column=2, padx=(0, 8))
        self._button(actions, '保存设置', save, accent=True).grid(row=0, column=3)

    def _schedule_tick(self):
        if self._stop_deadline is not None:
            if time.monotonic() >= self._stop_deadline and not self.stopping:
                self._append_log('局末等待已超时，停止当前任务。')
                self.stop_run()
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
                    and self.main_tabs.select() != str(self.plan_page) and self._keybinds_window is None):
                self._append_log('已到北京时间自动开始时刻。')
                self.start_auto()
            else:
                self._append_log('定时启动已跳过：任务忙、设置中或匹配未解锁。')
        elif self._auto_running and not self.stopping:
            self.controller.stop_after_match = True
            if self.controller.damage_gate.state.active and self.plan.graceMinutes:
                self._stop_deadline = time.monotonic() + 60 * self.plan.graceMinutes
                self.plan_hint.set(f'定时停止 · 等待本局结束，最多 {self.plan.graceMinutes} 分钟')
                self._append_log(self.plan_hint.get())
            else:
                self.stop_run()

    def open_keybinds(self):
        self.open_settings()
        self.settings_tabs.select(self.hotkeys_page)

    def _close_keybinds(self):
        self.main_tabs.select(self.home_page)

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

    def _set_buttons(self, enabled: bool):
        state = "normal" if enabled else "disabled"
        blocked = self.controller is not None and self.controller.damage_gate.state.blocked
        self.observe_btn.configure(state=state)
        self.solo_btn.configure(state=state)
        mode_blocked = blocked and self.run_mode_var.get() == "auto"
        self.start_btn.configure(state="disabled" if (not enabled or mode_blocked) else "normal")
        self.review_btn.configure(state=state)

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
        if not self.closing:
            self._schedule_tick()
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
        self._auto_running = title == '全自动挂机'
        self.controller.stop_after_match = False
        self.controller.landing_click = self._auto_running and self.plan.fireEnabled
        self.controller.landing_interval = self.plan.fireIntervalSec
        strategy = self.strategy
        self.controller.strategy = strategy
        if strategy.secondary_password:
            self.controller.secondary_password = strategy.secondary_password
        self._append_log(f'细节设置：{strategy.mode_label} · 人称 {strategy.perspective} · 队伍 {strategy.team_play_mode} · '
                         f'补给{"开" if strategy.daily_supply else "关"} · 补点 {strategy.resource_fallback_mode} · '
                         f'进圈 {strategy.circle_entry_mode}/{strategy.circle_target_mode} · 打伤害 {strategy.damage_mode}')
        if self._auto_running:
            self.controller._daily_done_this_match = False
            self.controller._prestart_done = False
            apply_profile(self.controller, self.points, self.plan.profile)
            self._append_log(f'使用点位：{self.plan.profile}，共 {len(self.controller.target_points)} 个')
            if self.controller.landing_click and self.controller.solo_enabled:
                self._append_log('已开启单排自动拾枪，落地先检查背包，不执行落地左键。')
        self.controller.running = True
        self.controller.is_paused = False
        self.started_at = time.time()
        self.mode_label.configure(text=title)
        self._set_status("运行中", title, self.CYAN)
        self.control_actions.grid()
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
                    try:
                        self.controller.check_landing_bag()
                    except Exception:
                        self.controller.landing_click = self.controller._landing_pending = False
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
                from core.screen_ocr import close_ocr
                with contextlib.suppress(OSError):
                    close_ocr()
                if title == "全自动挂机":
                    with contextlib.suppress(Exception):
                        self.controller.toggle_desktop_icons(show=True)
                if not self.closing:
                    self.events.put(lambda: self._run_finished(failed))

        self.worker = threading.Thread(target=run_target, daemon=True)
        self.worker.start()

    def review_damage(self):
        self._launch_worker("复核结算", self.controller.review_damage)

    def _update_selected_mode(self):
        if self.run_mode_var.get() == "test":
            self.home_mode_title.set("靶场测试")
            self.home_mode_detail.set("在训练场测试识别和交互")
        else:
            self.home_mode_title.set("全自动挂机")
            self.home_mode_detail.set("自动启动游戏、匹配、跳伞和地面寻点")
        if self.controller is not None:
            self._set_buttons(True)

    def start_selected(self):
        if self.run_mode_var.get() == "test":
            self.start_test()
        else:
            self.start_auto()

    def start_auto(self):
        gate_state = getattr(getattr(self.controller, "damage_gate", None), "state", None)
        if gate_state is not None and gate_state.blocked:
            self._set_status("匹配已锁定", "请复核有伤害的结算页", self.AMBER)
            return
        if self.controller and not profiles(self.points).get(self.plan.profile):
            self._append_log(f'无法启动：{self.plan.profile} 在模板中没有 BP 点位，请选择其他地图。')
            self._set_status('缺少 BP 点位', '请到地图与定时中选择有点位的地图', self.AMBER)
            return
        self._launch_worker("全自动挂机", self.controller.run)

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
        if not auto or not self.controller or 'f10' in self.controller.keybinds.values():
            return
        if self.started_at:
            if not self.stopping and self._auto_running:
                self.stop_run()
            return
        if self._keybinds_window is not None or self.auto_btn.cget('state') != 'normal':
            return
        hwnd = user32.FindWindowW(None, "PUBG：绝地求生 ")
        if self.root.focus_displayof() is not None or (hwnd and user32.GetForegroundWindow() == hwnd):
            self.start_auto()

    def _poll_f8(self):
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
        self._auto_running = False
        self._stop_deadline = None
        self._update_plan_hint()
        self.pause_btn.configure(state="disabled", text="暂停")
        self.stop_btn.configure(state="disabled")
        self.control_actions.grid_remove()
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

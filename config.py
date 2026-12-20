# pubg2/config.py

class Config:
    # --- 路径配置 ---
    # 默认使用项目相对路径，也可用环境变量覆盖，方便克隆到其他电脑运行。
    from pathlib import Path
    import os

    ROOT_DIR = Path(__file__).resolve().parent
    IMAGE_DIR = os.getenv("PUBG_BOT_IMAGE_DIR", str(ROOT_DIR / "image"))
    MODEL_PATH = os.getenv(
        "PUBG_BOT_MODEL_PATH",
        str(ROOT_DIR / "pubg_toilet_model-7" / "weights" / "best.pt"),
    )
    KEYBINDS_PATH = os.getenv("PUBG_BOT_KEYBINDS", str(ROOT_DIR / "keybinds.json"))

    # --- 镜头与识别 ---
    CAMERA_STEP_MS = 6         # 分步间隔，单位毫秒
    CAMERA_DURATION_SCALE = 1.0  # 越大转向越缓；不影响俯冲、回正和掉头的固定时长
    CAMERA_SWAY = 4.0          # 大幅水平转向时的垂直弧度峰值（鼠标计数），0 关闭
    # --- 真人化输入 ---
    # 按键按住时长、点击节奏、鼠标轨迹、镜头时长始终随机化，不提供切回固定节奏的开关。
    ENDGAME_INTERVAL = 0.8     # 移动时后台扫描结算按钮的最短间隔（秒）
    INTERACT_FULL_SCAN = 0.7   # F 提示中心区域未命中时的全屏补查间隔（秒），0 每帧全屏
    YOLO_IMGSZ = 640

    # --- 游戏参数 ---
    REF_WIDTH = 1000
    REF_HEIGHT = 1000
    MAP_SIZE = 1050
    JUMP_DISTANCE_THRESHOLD = 150
    SECONDARY_PASSWORD = ""  # 例如"你的二级密码"
    # --- 精确跳伞点位 ---
    TARGET_POINTS = [
        {"id": 1, "x": 544, "y": 577, "name": "精确厕所_1"},
        {"id": 2, "x": 529, "y": 211, "name": "精确厕所_2"},
        {"id": 3, "x": 645, "y": 465, "name": "精确厕所_3"},
        {"id": 4, "x": 596, "y": 508, "name": "精确厕所_4"},
        {"id": 5, "x": 662, "y": 412, "name": "精确厕所_5"},
        {"id": 6, "x": 312, "y": 626, "name": "精确厕所_6"},
        {"id": 8, "x": 305, "y": 163, "name": "精确厕所_8"},
        {"id": 9, "x": 339, "y": 161, "name": "精确厕所_9"},
    ]

    # --- 视觉模板匹配阈值 ---
    THRESHOLDS = {
        'start_btn': 0.75, 'loading': 0.85, 'count4': 0.65,
        'user': 0.4, 'feiji': 0.55, 'target': 0.65,
        'naozhong': 0.70, 'leave_game': 0.65,
        'password': 0.88,'err':0.80,'confirm2':0.80,
        'back': 0.8, 'next': 0.80, 'confirm': 0.80, 'close': 0.80
    }


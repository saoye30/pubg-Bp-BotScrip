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

    # 打伤害模型（原版 v26.onnx：YOLO26s，2 类 head/body，输入 320×320）。
    # 仓库不提交该模型（体积大、来自本地解包资源）；默认先在 models/ 找，
    # 找不到再到本地 _unpacked 客户端资源里找，最后才用环境变量显式指定的路径。
    def _find_damage_model(root: "Path", override: str | None) -> str:
        if override:
            return override
        direct = root / "models" / "v26.onnx"
        if direct.is_file():
            return str(direct)
        for candidate in root.glob("*/_unpacked/client_files/models/v26.onnx"):
            return str(candidate)
        return str(direct)

    DAMAGE_MODEL_PATH = _find_damage_model(
        ROOT_DIR, os.getenv("PUBG_BOT_DAMAGE_MODEL_PATH"))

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
    # --- BP 跳伞点位由本地模板动态载入；不再内置旧地图坐标 ---
    TARGET_POINTS = []

    # --- 视觉模板匹配阈值 ---
    THRESHOLDS = {
        'start_btn': 0.75, 'loading': 0.85, 'count4': 0.65,
        'user': 0.4, 'feiji': 0.55, 'target': 0.65,
        'naozhong': 0.70, 'leave_game': 0.65,
        'password': 0.88,'err':0.80,'confirm2':0.80,
        'back': 0.8, 'next': 0.80, 'confirm': 0.80, 'close': 0.80
    }


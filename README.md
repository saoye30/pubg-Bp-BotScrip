# PUBG 全自动挂机与智能目标检测脚本 (pubg-Bot-Scrip)

这是一个基于 Python 开发的 PUBG (绝地求生) 自动化挂机与图像识别辅助脚本。项目核心结合了 **YOLOv8 (Ultralytics)** 目标检测框架，用于实时识别游戏内场景，并结合底层键鼠驱动实现自动化操作。本项目是一款完全免费开源的PUBG自动挂机脚本，现阶段仅支持在艾伦格厕所点位自动挂机刷取BP，后续会迭代适配更多地图点位。
游戏内语言需要设置中文简体，因为识图只做了中文的，且关闭色盲模式，分辨率画质帧数无要求限制，但画面比例最好为16:9，比如1280x720，1920x1080，2560x1440，不过既然挂机，建议1280x720，画质和渲染比例也可以适当降低。
---

## ✨ 核心功能

- **🚀 全自动挂机模式**：全自动拉起游戏客户端、自动参与匹配、自动完成跳伞等循环操作。
- **🧠 YOLOv8 智能目标识别**：内置 YOLOv8 深度学习模型，可对游戏画面（厕所、门框等）进行高精度实时检测。
- **🖱️ 键鼠自动化控制**：采用 `PyDirectInput` 发送游戏内移动、视角和交互操作，支持暂停、停止与失焦保护。

---

## 🛠️ 环境准备与安装指南

为了保证脚本在游戏运行时的图像识别流畅度 (FPS)，强烈建议电脑配备 **NVIDIA 显卡** 以开启 CUDA 硬件加速。

### 1. 克隆或下载项目
在本地终端执行或直接在 GitHub 下载 ZIP 解压：
```bash
git clone [https://github.com/saoye30/pubg-Bp-BotScrip.git](https://github.com/saoye30/pubg-Bp-BotScrip.git)
cd pubg-Bot-Scrip
2. 安装基础依赖
确保你的电脑已安装 Python 3.13 或以上版本。在项目根目录下运行以下命令，一键安装所有必要的第三方库（包含 OpenCV、YOLOv8 核心库、PyAutoGUI 等）：
pip install -r requirements.txt

3. 配置显卡加速（可选，强烈推荐 🚀）
默认安装的 PyTorch 可能是 CPU 版本，运行 YOLOv8 会有较大延迟。若有 NVIDIA 显卡，请执行以下命令切换为 CUDA 加速版本：
# 卸载默认的 CPU 版 torch
pip uninstall torch torchvision torchaudio

# 安装对应 CUDA 版本的 PyTorch（以 CUDA 12.4 为例，可根据自身显卡驱动调整）
pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)

最后config.py文件设置路径
## 🎮 键位设置

控制台顶部的「键位设置」按钮可以修改所有游戏键位：前进/后退/左移/右移、冲刺、静步、跳跃、蹲下、交互(F)、地图(M)、小地图(N)、视角(V)、背包(Tab)、确认、取消、删除标点。
保存后立即生效并写入项目根目录的 `keybinds.json`，下次启动自动读取；「恢复默认」可一键填回默认键位。
键名使用 `w / a / s / d / shift / ctrl / space / tab / esc / enter / delete / f1~f12 / up / down / left / right` 这类写法，不区分大小写，且不允许两个动作绑同一个键。

## ⚙️ 核心参数配置（运行前必看 ⚠️）

在首次运行脚本前，请务必先打开项目中的 `config.py` 文件，根据你本地的实际情况修改以下核心配置（参考代码中的 `class Config`）：

### 1. 核心配置项说明

```python
class Config:
    # 1. 游戏截图/图片资源存放路径
    # ⚠️ 必须修改为你本地电脑上的绝对路径，否则程序无法读取和保存图片！
    IMAGE_DIR = r"项目目录\image"

    # 2. YOLOv8 模型权重路径
    # 默认支持原生的 .pt 格式，或导出的 TensorRT .engine 加速格式（推荐路径指向你的 best 权重文件）
    MODEL_PATH = r"项目目录\pubg_toilet_model-7\weights\best.pt"

    # 3. 游戏二级密码
    # 用于全自动挂机场景下自动解锁二级密码。请填入你自己的 6 位游戏二级密码
    SECONDARY_PASSWORD = "你的二级密码"


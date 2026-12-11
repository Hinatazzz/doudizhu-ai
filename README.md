# Doudizhu AI Advisor（本地斗地主 AI 实时视觉辅助与记牌器）

一个基于 **OpenCV 视觉识别 + 状态机追踪 + DouZero (WP/ADP) + Alpha-Beta 残局求解 + PyQt5 置顶侧边栏** 的本地斗地主 AI 实时决策参考与记牌软件（纯视觉分析与决策提示，**不含任何自动点击/鼠标操控代码**）。

> **免责声明**：本项目完全开源，仅供计算机视觉、强化学习（DouZero）、博弈树搜索与桌面 UI 开发学习交流使用。请遵守相关平台服务协议，勿用于任何违规用途。

---

## 界面预览

<p align="center">
  <img src="docs/preview.png" alt="Doudizhu AI Advisor 悬浮窗界面预览（叫分阶段与出牌实战推荐）" width="760">
</p>

> 左侧为**叫分阶段**（叫牌评分 + 牌力强度 + 实时记牌），右侧为**出牌实战阶段**（置顶双排 15 牌记牌器 + 3 张底牌明暗 + 防炸预警 + 实时校准胜率 + 残局必胜标签 + Top3 候选）。

---

## 核心特性

### 1. 高精度实时牌面与桌面状态识别（~70ms / 帧）
- **牌边分割手牌识别**（`vision.py`）：按白牌纸底与竖向边缘投影切分槽位 + 2D 绿通道滑窗分类，兼容 1~20 张手牌、双王、选中抬起及纵轴锚点自适应偏移（`±20px`）。
- **三区独立出牌识别**：严格隔离左家 / 右家 / 我方出牌区，支持 8+ 张双行换行长顺子、连对、飞机、四带二、三带一/二、炸弹与王炸，动画遮挡帧诚实标 `?` 不盲猜。
- **全桌面信号检测**（`table_state.py`）：
  - 多证据联合判定 **大厅 / 叫分 / 出牌** 阶段（无需依赖游戏内记牌器）。
  - 空心闹钟外环模板 + 操作按钮双重检测 **当前轮到谁**。
  - 叫分气泡（不叫 / 1 / 2 / 3 分）+ 按钮亮灰反推最高叫分。
  - 左右翻页牌剩余张数（0~20，B 通道自动去除 1~2 张报警红圈干扰）。
  - 顶部 **3 张地主底牌** 点数与亮/暗（未出/已出）状态识别。
  - 顶栏自带记牌器 OCR 自愈校准（半局启动一帧对齐大中牌剩余数与「场外无炸」确认）。

### 2. 整局状态机与 AI 决策引擎
- **整局状态机**（`game_tracker.py`）：自动分割新局、开局锁定地主（免疫顺子/炸弹特效人物离屏）、剩余张数差交叉校验、全 15 种牌（`大王 ~ 3`）实时场外记牌与防炸/报单预警、最近 4 手出牌流水。
- **校准胜率 + 三档 AI 策略**（`live_assist.py` / `assist_agent.py`）：
  - **胜率优先（WP，默认）**：严格按实时校准胜率降序推荐最高胜率着法。
  - **策略均衡（Blend）**：胜率第一梯队内结合 ADP 挑选高净收益打法。
  - **策略冲分（ADP）**：按期望净得分（炸弹翻倍/春天收益）激进决策。
  - 内置蒙特卡洛外部残牌抽样 + 地主未出明牌底牌固定注入，修复未知牌截断造成的胜率虚高。
- **轻量 Alpha-Beta 残局求解器**（`endgame_solver.py`）：三家手牌均较少时自动触发精确博弈树搜索，发现确定必胜路径时标出 **`★ 残局必胜`**。
- **叫牌评分模型**（`bid_assist.py`）：结合当前场上最高叫分给出 `叫 1/2/3 分 / 不叫` 建议。

### 3. 现代深色等高竖状侧边栏（`advisor_gui.py`）
- **等高磁吸侧边栏**：宽 352px 修长竖栏，高度自动与游戏窗口齐平，支持贴左/贴右自动跟随与游戏最小化自动隐藏。
- **置顶双排大字记牌器**：上方直接显示全 15 牌场外剩余张数（双王未出或外剩 4 张暗炸自动红底警示）、3 张底牌明牌、高危预警与最近出牌流水。
- **后台线程零卡顿**：抓屏、识别与推理全在 `QThread` 子线程运行；支持全局快捷键 **`F8`** 一键开关鼠标穿透、8 秒未行动呼吸闪烁提醒与 `config.json` 偏好记忆。
- **全赛事进程兼容**（`window_capture.py`）：按进程与屏幕内 Z-Order 自动锁定正在游玩的牌桌窗口，剔除屏幕外后台预热窗口，并支持「换窗口」手动切换。

---

## 目录结构

```text
doudizhu-ai/
├── advisor_gui.py         # PyQt5 等高竖状悬浮窗主入口
├── advisor.py             # 单帧 CLI 统一入口（叫分/出牌）
├── vision.py              # 手牌 / 三区出牌 / 顶部三底牌 / 纵轴自适应识别
├── table_state.py         # 阶段 / 闹钟轮次 / 按钮 / 气泡 / 翻页数字 / 顶栏记牌OCR
├── game_tracker.py        # 整局状态机、记牌自愈、预警与出牌流水
├── window_capture.py      # 窗口定位、幽灵窗口过滤与抓屏
├── live_assist.py         # DouZero WP/ADP 推理、蒙特卡洛采样与残局接入
├── endgame_solver.py      # Alpha-Beta 残局精确求解器
├── assist_agent.py        # WinRateAgent 胜率校准与中文牌面格式化
├── bid_assist.py          # 叫地主神经网络模型推理
├── play.py                # 本地离线人机对打
├── eval_recognition.py    # 识别模块批量评测脚本
├── templates/             # 手牌点数模板
├── ui_game_templates/     # 闹钟、气泡、翻页数字、底牌王与顶栏记牌器模板
├── weights/               # bid_weights.pkl 叫牌模型权重
├── DouZero-main/          # DouZero 引擎源码与 WP/ADP 预训练权重
├── requirements.txt       # Python 依赖清单
└── run_advisor.bat        # Windows 启动脚本
```

---

## 快速开始（Windows 10 / 11）

### 方式一：直接下载免安装版（推荐，无需安装 Python / Git）

1. 前往本仓库的 [Releases 页面](https://github.com/Hinatazzz/doudizhu-ai/releases)，下载最新版压缩包（如 `Doudizhu-AI-Advisor-v1.0.0-win64.zip`）。
2. 将压缩包解压到任意英文或中文路径（如 `D:\DoudizhuAI\`）。
3. 双击目录内的 **`DoudizhuAI.exe`** 即可直接启动悬浮窗（首次冷启动加载模型约需数秒，请稍候）。

> 提示：若 Windows Defender 弹出未知发布者提示，点击「更多信息 → 仍要运行」即可；如更放心也可选择下方「方式二：从源码运行」自行运行或构建。

### 方式二：从源码运行（推荐 Python 3.10 ~ 3.13）

```bash
git clone https://github.com/Hinatazzz/doudizhu-ai.git
cd doudizhu-ai

python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
```

> 注意：`GitPython` 为必装依赖（`DouZero-main` 内部导入链需要；代码内已设置 `GIT_PYTHON_REFRESH=quiet`，即使本机未安装 Git 也能正常启动）。

```bash
# 启动实时悬浮窗（或直接双击 run_advisor.bat）
venv\Scripts\python.exe advisor_gui.py

# 单张截图 CLI 分析
venv\Scripts\python.exe advisor.py path/to/screenshot.jpg

# 本地离线人机对打
venv\Scripts\python.exe play.py --seat landlord
```

### 快捷键与操作说明
- **`F8`**（全局热键）：一键开启 / 关闭悬浮窗**鼠标穿透**模式。
- **拖拽磁吸**：将悬浮窗拖近游戏窗口左/右边缘自动等高吸附；可点击 **`等高吸附`** 按钮开关。
- **策略切换**：点击底部紫色按钮可在 **`胜率优先` → `策略:均衡` → `策略:冲分`** 之间循环切换（自动记忆到 `config.json`）。
- **`换窗口`**：同时开启多个牌桌或大厅窗口时手动切换锁定目标。
- **`存快照`**：遇到特殊画面识别异常时，一键保存当前归一化帧到 `debug_shots/` 用于调试。

---

## 开发与 AI 技术栈

本项目是 **AI 辅助工程开发** 与 **本地强化学习 / 计算机视觉推理** 结合的实践作品：

### 1. 辅助开发所使用的 AI 工具与模型
- **AI 编程助手**：主要使用 **Google Antigravity** 与 **WorkBuddy** 进行全流程协作开发（涵盖 OpenCV 识别算法重写、桌面状态机、胜率校准、残局求解器、PyQt5 界面重构、自动化测试与打包发布）。
- **协作大模型**：开发与调试过程中使用了 **Google Gemini** 与 **Anthropic Claude** 系列模型协助代码编写、缺陷排查与文档整理。

### 2. 软件运行时本地 AI 引擎（完全离线运行，不消耗云端 API）
- **出牌决策模型**：深度蒙特卡洛强化学习 **DouZero**（集成 `douzero_WP` 胜率优先模型与 `douzero_ADP` 冲分模型）+ 蒙特卡洛外部残牌抽样。
- **叫牌评估模型**：基于 PyTorch 的一维卷积 + 全连接网络 **Net2**（`weights/bid_weights.pkl`）。
- **残局精确求解**：基于置换表与启发式剪枝的 **Alpha-Beta 博弈树搜索**（`endgame_solver.py`）。
- **牌面与界面识别**：纯本地 **OpenCV + NumPy** 牌边分割、多通道模板匹配与状态机自愈校准。

---

## 开源许可与致谢
- 本项目代码基于 **MIT License** 开源，详见 [LICENSE](LICENSE)。
- 出牌决策引擎与预训练权重来自 [kwai/DouZero](https://github.com/kwai/DouZero)（Apache-2.0 License）。

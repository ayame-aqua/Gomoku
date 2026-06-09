# Gomoku（五子棋 AI）

基于 AlphaZero 思路的五子棋 AI：深度学习策略-价值网络 + 蒙特卡洛树搜索（MCTS）+ 自对弈训练。

## 功能特性

- **图形界面（GUI）**：人机对战（执黑/执白）、AI 对 AI 观战
- **后台训练**：在 GUI 中启动自对弈训练，边玩边练
- **命令行模式（CLI）**：终端与 AI 对弈
- **训练模式**：纯命令行自对弈 + 网络训练循环

## 技术栈

| 组件 | 用途 |
|------|------|
| Python | 主语言 |
| PyTorch | 残差策略-价值网络 |
| Pygame | 图形界面 |
| NumPy | 棋盘状态与数值计算 |

## 项目结构

```
├── main.py      # 程序入口，支持 gui / train / cli 三种模式
├── game.py      # 棋盘与对局逻辑（落子、胜负判定、状态编码）
├── network.py   # ResNet 策略-价值网络及训练封装
├── mcts.py      # MCTS 搜索与 MCTS 玩家
├── train.py     # 自对弈数据收集、训练循环、后台训练器
├── gui.py       # Pygame 图形界面
├── models/      # 模型权重保存目录（.pth）
└── requirements.txt
```

## 环境要求

- Python 3.8+
- 建议使用虚拟环境

### 安装

```bash
# 创建并激活虚拟环境（Windows）
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python -m venv .venv
source .venv/bin/activate

# 安装依赖（CPU 版，无显卡或开发机）
pip install -r requirements.txt
```

### NVIDIA GPU 加速（推荐，如 RTX 4060 Ti）

默认 `pip install torch` 可能是 **CPU 版**，检测不到显卡。有 NVIDIA 显卡时请改装 **CUDA 版 PyTorch**：

```bash
# 先创建虚拟环境并激活，再执行（CUDA 12.4，适配 4060 Ti）
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 其余依赖
pip install numpy pygame
```

验证 GPU 是否可用：

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 应输出: True NVIDIA GeForce RTX 4060 Ti
```

启动程序时会自动打印计算设备。有 GPU 时：
- 神经网络推理与训练在 **GPU** 上执行
- MCTS 搜索仍在 **CPU** 上，但 CPU 占用会明显降低
- 自动提高 MCTS 模拟次数（更强棋力）

强制使用 CPU：`python main.py --cpu`

## 运行方式

### 图形界面（默认）

```bash
python main.py
# 或
python main.py --mode gui
```

启动后可在右侧选择：人机对战、AI 观战、后台训练等。

### 训练模式

```bash
python main.py --mode train
```

常用参数示例：

```bash
python main.py --mode train --iterations 100 --selfplay 10 --playout 400 --epochs 5 --lr 0.002
python main.py --mode train --load models/best_model.pth
```

### 命令行对战

```bash
python main.py --mode cli
```

按提示输入 `行 列`（如 `7 7`）落子；输入 `quit` 退出。

## 棋盘规则

- **棋盘**：19×19
- **胜负**：任意方向五子连珠即获胜
- **先后**：黑先白后

## 模型文件

训练与对弈使用的权重保存在 `models/` 目录，**最多保留最近 5 个**，默认自动加载最新版本：

| 前缀 | 说明 |
|------|------|
| `play_*.pth` | 人机对战 / AI 观战每局结束后保存 |
| `bg_*.pth` | 后台训练每 20 局保存一次 |
| `train_*.pth` | 命令行训练模式每轮迭代保存 |

程序启动时会自动加载 `models/` 中**最新**的模型文件。模型权重已纳入 Git 仓库，克隆后即可使用；本地运行时仍会自动轮转，仅保留最近 5 个文件。

## GUI 快捷键

| 按键 | 功能 |
|------|------|
| `R` | 重新开始当前对局 |
| `ESC` | 退出程序 |

## 算法概要

1. **策略-价值网络**：4 通道棋盘输入，输出落子概率与局面价值
2. **MCTS**：以网络先验指导 UCB 搜索，结合访问次数选点
3. **自对弈训练**：MCTS 自对弈生成 (状态, 策略, 胜负) 数据，监督更新网络

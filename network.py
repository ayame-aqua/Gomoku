"""
策略-价值网络 (Policy-Value Network)
基于ResNet架构，同时输出策略概率和价值评估
灵感来自AlphaZero
"""
import threading
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# 限制 PyTorch CPU 线程，避免 MCTS 推理时占满所有核心（GPU 模式下 MCTS 仍在 CPU 上跑）
_torch_threads = min(4, max(1, (os.cpu_count() or 4) // 2))
torch.set_num_threads(_torch_threads)


def cuda_available():
    return torch.cuda.is_available()


def get_device_name():
    """返回当前可用计算设备描述"""
    if torch.cuda.is_available():
        return f"GPU ({torch.cuda.get_device_name(0)})"
    return "CPU"


def print_device_info():
    """启动时打印计算设备"""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram = props.total_memory / (1024 ** 3)
        print(f"  计算设备: GPU — {props.name} ({vram:.1f} GB)")
    else:
        print("  计算设备: CPU（未检测到 CUDA，如需 GPU 请安装 CUDA 版 PyTorch）")


def recommended_mcts_config(use_gpu=True):
    """根据设备推荐 MCTS 参数 (n_playout, batch_size)"""
    if use_gpu and cuda_available():
        return 200, 32
    return 80, 16


class ConvBlock(nn.Module):
    """卷积块: Conv -> BatchNorm -> ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    """残差块"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        
    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class PolicyValueNet(nn.Module):
    """策略-价值网络"""
    
    def __init__(self, board_width=19, board_height=19, num_res_blocks=6, channels=64):
        super().__init__()
        self.board_width = board_width
        self.board_height = board_height
        self.channels = channels
        
        # 输入通道: 4 (当前玩家棋子, 对手棋子, 最后一步, 当前玩家标识)
        in_channels = 4
        
        # 初始卷积
        self.conv_block = ConvBlock(in_channels, channels)
        
        # 残差块
        self.res_blocks = nn.ModuleList([ResBlock(channels) for _ in range(num_res_blocks)])
        
        # 策略头 (Policy Head)
        self.policy_conv = nn.Conv2d(channels, 2, 1)  # 1x1卷积降维
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * board_width * board_height, 
                                    board_width * board_height)
        
        # 价值头 (Value Head)
        self.value_conv = nn.Conv2d(channels, 1, 1)  # 1x1卷积降维
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(board_width * board_height, 64)
        self.value_fc2 = nn.Linear(64, 1)
        
    def forward(self, x):
        # 共享特征提取
        out = self.conv_block(x)
        for block in self.res_blocks:
            out = block(out)
            
        # 策略头
        policy = F.relu(self.policy_bn(self.policy_conv(out)))
        policy = policy.view(policy.size(0), -1)
        policy_logits = self.policy_fc(policy)
        policy = F.log_softmax(policy_logits, dim=1)
        
        # 价值头
        value = F.relu(self.value_bn(self.value_conv(out)))
        value = value.view(value.size(0), -1)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))
        
        return policy, value
    
    def _decode_policy(self, log_policy, legal_moves=None):
        """将 log_softmax 输出解码为概率分布"""
        if legal_moves is not None:
            masked = np.full(log_policy.shape, -np.inf)
            masked[legal_moves] = log_policy[legal_moves]
            log_max = np.max(masked[legal_moves])
            policy = np.exp(masked - log_max)
            policy_sum = policy[legal_moves].sum()
            if policy_sum > 0:
                policy /= policy_sum
            else:
                policy = np.zeros_like(policy)
                policy[legal_moves] = 1.0 / len(legal_moves)
        else:
            policy = np.exp(log_policy)
        return policy

    def predict(self, board_state, legal_moves=None):
        """单样本预测"""
        policies, values = self.predict_batch([board_state], [legal_moves])
        return policies[0], values[0]

    def predict_batch(self, board_states, legal_moves_list=None):
        """批量预测，显著降低 MCTS 推理开销"""
        self.eval()
        with torch.inference_mode():
            batch = np.stack([np.ascontiguousarray(s) for s in board_states])
            states = torch.from_numpy(batch).float().to(next(self.parameters()).device)
            log_policy, value = self(states)
            log_policy = log_policy.cpu().numpy()
            values = value.cpu().numpy().reshape(-1)
            if legal_moves_list is None:
                legal_moves_list = [None] * len(board_states)
            policies = [
                self._decode_policy(log_policy[i], legal_moves)
                for i, legal_moves in enumerate(legal_moves_list)
            ]
        return policies, values


class PolicyValueNetWrapper:
    """策略-价值网络封装类，方便训练和推理"""
    
    def __init__(self, board_width=19, board_height=19, 
                 num_res_blocks=6, channels=64,
                 model_file=None, use_gpu=True):
        self.board_width = board_width
        self.board_height = board_height
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.device = torch.device('cuda' if self.use_gpu else 'cpu')
        self._lock = threading.Lock()
        
        # 创建网络
        self.net = PolicyValueNet(board_width, board_height, 
                                   num_res_blocks, channels).to(self.device)
        
        # 优化器
        self.lr = 2e-3
        self.optimizer = torch.optim.Adam(self.net.parameters(), 
                                           lr=self.lr, weight_decay=1e-4)
        
        # 加载模型
        if model_file:
            self.load_model(model_file)
            
    def policy_value(self, board_state, legal_moves=None):
        """获取策略和价值(线程安全)"""
        with self._lock:
            return self.net.predict(board_state, legal_moves=legal_moves)

    def policy_value_batch(self, board_states, legal_moves_list):
        """批量获取策略和价值(线程安全)"""
        with self._lock:
            return self.net.predict_batch(board_states, legal_moves_list)
    
    def train_step(self, batch_states, batch_probs, batch_values, lr=None):
        """一步训练(线程安全)"""
        with self._lock:
            self.net.train()
            if lr is not None:
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = lr
                    
            states = torch.from_numpy(np.array(batch_states)).float().to(self.device)
            target_probs = torch.from_numpy(np.array(batch_probs)).float().to(self.device)
            target_values = torch.from_numpy(np.array(batch_values)).float().to(self.device)
            
            # 前向传播
            log_policy, value = self.net(states)
            
            # 策略损失: 交叉熵
            policy_loss = -torch.mean(torch.sum(target_probs * log_policy, dim=1))
            # 价值损失: MSE
            value_loss = F.mse_loss(value.view(-1), target_values)
            
            total_loss = policy_loss + value_loss
            
            # 反向传播
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            
            return total_loss.item(), policy_loss.item(), value_loss.item()
    
    def save_model(self, filepath, verbose=True):
        """保存模型"""
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        checkpoint = {
            'model_state_dict': self.net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }
        torch.save(checkpoint, filepath)
        if verbose:
            print(f"模型已保存到 {filepath}")
        
    def load_model(self, filepath):
        """加载模型"""
        if os.path.exists(filepath):
            checkpoint = torch.load(filepath, map_location=self.device)
            self.net.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print(f"模型已从 {filepath} 加载")
        else:
            print(f"模型文件 {filepath} 不存在，使用随机初始化")

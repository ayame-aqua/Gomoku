"""
自对弈训练模块
实现AlphaZero风格的自对弈训练循环:
1. 自对弈生成训练数据
2. 用数据训练神经网络
3. 评估新模型是否更强
4. 循环迭代
"""
import numpy as np
import os
import threading
import time
from collections import deque
from game import Board
from network import PolicyValueNetWrapper
from mcts import MCTSPlayer
from model_manager import (
    get_latest_model, save_rotating, BG_SAVE_INTERVAL, KEEP_COUNT,
)


class SelfPlayWorker:
    """自对弈工作器"""
    
    def __init__(self, policy_value_net, n_playout=400, c_puct=5.0):
        self.policy_value_net = policy_value_net
        self.n_playout = n_playout
        self.c_puct = c_puct
        
    def policy_value_fn(self, board_state, legal_moves=None):
        """策略-价值函数(供MCTS调用)"""
        return self.policy_value_net.policy_value(board_state, legal_moves=legal_moves)

    def policy_value_batch_fn(self, board_states, legal_moves_list):
        return self.policy_value_net.policy_value_batch(board_states, legal_moves_list)
    
    def self_play(self, temp=1.0, temp_threshold=10, is_shown=False):
        """执行一局自对弈，返回训练数据
        temp: 初始温度
        temp_threshold: 前N步使用温度temp，之后温度降为0
        """
        board = Board()
        board.init_board()
        
        mcts_player = MCTSPlayer(
            self.policy_value_fn, self.c_puct, self.n_playout,
            is_selfplay=True,
            policy_value_batch_fn=self.policy_value_batch_fn,
            batch_size=16,
        )
        
        states, probs, current_players = [], [], []
        game_length = 0
        
        while True:
            current_players.append(board.current_player)
            
            # 前几步使用较高温度增加探索
            current_temp = temp if game_length < temp_threshold else 0.1
            
            move, move_probs = mcts_player.get_action(board, temp=current_temp, return_prob=True)
            
            # 保存训练数据
            state = board.current_state()
            states.append(state)
            probs.append(move_probs)
            
            # 执行落子
            board.do_move(move)
            game_length += 1
            
            if is_shown and game_length % 10 == 0:
                print(f"  自对弈第 {game_length} 步")
                
            # 判断游戏结束
            end, winner = board.game_end()
            if end:
                winners_z = np.zeros(len(current_players))
                if winner != -1:
                    winners_z[np.array(current_players) == winner] = 1.0
                    winners_z[np.array(current_players) != winner] = -1.0
                            
                if is_shown:
                    if winner != -1:
                        print(f"  自对弈结束，玩家 {winner} 获胜! 共 {game_length} 步")
                    else:
                        print(f"  自对弈结束，平局! 共 {game_length} 步")
                        
                return winner, list(zip(states, probs, winners_z))


class Trainer:
    """训练管理器"""
    
    def __init__(self, board_width=19, board_height=19,
                 num_res_blocks=6, channels=64,
                 n_playout=400, c_puct=5.0,
                 batch_size=256, buffer_size=10000,
                 model_dir='models', use_gpu=True):
        
        self.board_width = board_width
        self.board_height = board_height
        self.n_playout = n_playout
        self.c_puct = c_puct
        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.model_dir = model_dir
        
        os.makedirs(model_dir, exist_ok=True)
        
        # 创建网络
        self.policy_value_net = PolicyValueNetWrapper(
            board_width, board_height, num_res_blocks, channels, use_gpu=use_gpu)
        
        # 评估基准模型(上一版最佳模型)
        self.eval_baseline_net = PolicyValueNetWrapper(
            board_width, board_height, num_res_blocks, channels, use_gpu=use_gpu)
        self._init_eval_baseline()
        
        # 训练数据缓冲区
        self.data_buffer = deque(maxlen=buffer_size)
        
        # 自对弈工作器
        self.self_play_worker = SelfPlayWorker(self.policy_value_net, n_playout, c_puct)
        
        # 训练统计
        self.total_games = 0
        self.total_steps = 0
        
    def _init_eval_baseline(self):
        """初始化评估基准模型"""
        latest = get_latest_model()
        if latest:
            self.eval_baseline_net.load_model(latest)
        else:
            self.eval_baseline_net.net.load_state_dict(
                self.policy_value_net.net.state_dict())
        
    def _update_eval_baseline(self):
        """将当前网络同步为评估基准"""
        self.eval_baseline_net.net.load_state_dict(
            self.policy_value_net.net.state_dict())
        
    def collect_selfplay_data(self, n_games=1, temp=1.0, is_shown=False):
        """收集自对弈数据"""
        for i in range(n_games):
            winner, play_data = self.self_play_worker.self_play(temp=temp, is_shown=is_shown)
            self.data_buffer.extend(play_data)
            self.total_games += 1
            if is_shown:
                print(f"完成第 {i+1}/{n_games} 局自对弈, 胜者: {winner}, "
                      f"数据量: {len(play_data)}, 缓冲区: {len(self.data_buffer)}")
                      
    def train(self, n_epochs=5, lr=2e-3, is_shown=False):
        """训练网络"""
        if len(self.data_buffer) < self.batch_size:
            if is_shown:
                print(f"数据不足({len(self.data_buffer)}/{self.batch_size})，跳过训练")
            return 0, 0, 0
            
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        
        for epoch in range(n_epochs):
            # 随机采样
            mini_batch = np.random.choice(len(self.data_buffer), self.batch_size, replace=False)
            
            batch_states = []
            batch_probs = []
            batch_values = []
            
            for idx in mini_batch:
                state, prob, value = self.data_buffer[idx]
                batch_states.append(state)
                batch_probs.append(prob)
                batch_values.append(value)
                
            loss, policy_loss, value_loss = self.policy_value_net.train_step(
                batch_states, batch_probs, batch_values, lr=lr
            )
            
            total_loss += loss
            total_policy_loss += policy_loss
            total_value_loss += value_loss
            self.total_steps += 1
            
        avg_loss = total_loss / n_epochs
        avg_policy_loss = total_policy_loss / n_epochs
        avg_value_loss = total_value_loss / n_epochs
        
        if is_shown:
            print(f"训练完成: loss={avg_loss:.4f}, "
                  f"policy_loss={avg_policy_loss:.4f}, "
                  f"value_loss={avg_value_loss:.4f}")
            
        return avg_loss, avg_policy_loss, avg_value_loss
    
    def evaluate(self, n_games=10, is_shown=False):
        """评估当前模型(与上一版最佳模型对战)"""
        def current_policy_value_fn(state, legal_moves=None):
            return self.policy_value_net.policy_value(state, legal_moves=legal_moves)
        
        def baseline_policy_value_fn(state, legal_moves=None):
            return self.eval_baseline_net.policy_value(state, legal_moves=legal_moves)
        
        current_player = MCTSPlayer(current_policy_value_fn, self.c_puct, self.n_playout)
        baseline_player = MCTSPlayer(baseline_policy_value_fn, self.c_puct, self.n_playout)
        
        wins = 0
        for i in range(n_games):
            board = Board()
            board.init_board(start_player=1 if i % 2 == 0 else 2)
            p1, p2 = board.players
            current_player.set_player_ind(p1)
            baseline_player.set_player_ind(p2)
            players = {p1: current_player, p2: baseline_player}
            
            while True:
                current = board.current_player
                player = players[current]
                move = player.get_action(board)
                board.do_move(move)
                end, winner = board.game_end()
                if end:
                    if winner == p1:
                        wins += 1
                    current_player.reset_player()
                    baseline_player.reset_player()
                    break
                    
        win_rate = wins / n_games
        if is_shown:
            print(f"评估结果: 对上一版最佳模型胜率 {win_rate:.1%} ({wins}/{n_games})")
        return win_rate
    
    def save_model(self, tag='train', keep=KEEP_COUNT):
        """轮转保存模型，仅保留最近 keep 个"""
        return save_rotating(self.policy_value_net, tag=tag, keep=keep)
    
    def load_model(self, filepath=None):
        """加载模型，默认加载最新版本"""
        path = filepath or get_latest_model()
        if path:
            self.policy_value_net.load_model(path)
            return path
        return None
        
    def run_training_loop(self, n_iterations=100, n_selfplay_games=10, 
                          n_train_epochs=5, n_eval_games=10,
                          temp=1.0, lr=2e-3, is_shown=True):
        """运行完整训练循环"""
        print("=" * 60)
        print("Gomoku 训练开始 (AlphaZero 风格)")
        print(f"棋盘: {self.board_width}x{self.board_height}")
        print(f"MCTS模拟次数: {self.n_playout}")
        print(f"训练迭代: {n_iterations}")
        print(f"每迭代自对弈: {n_selfplay_games}局")
        print(f"每迭代训练: {n_train_epochs}轮")
        print("=" * 60)
        
        best_win_rate = 0.0
        initial_lr = lr
        
        for iteration in range(n_iterations):
            print(f"\n--- 迭代 {iteration + 1}/{n_iterations} ---")
            
            # 学习率衰减: 每20轮减半
            current_lr = initial_lr * (0.5 ** (iteration // 20))
            if is_shown and iteration % 20 == 0:
                print(f"当前学习率: {current_lr:.6f}")
            
            # 1. 自对弈收集数据
            print("阶段1: 自对弈...")
            self.collect_selfplay_data(n_selfplay_games, temp=temp, is_shown=is_shown)
            
            # 2. 训练网络
            print("阶段2: 训练网络...")
            loss, p_loss, v_loss = self.train(n_train_epochs, lr=current_lr, is_shown=is_shown)
            
            # 3. 定期评估
            if (iteration + 1) % 5 == 0:
                print("阶段3: 评估...")
                win_rate = self.evaluate(n_eval_games, is_shown=is_shown)
                if win_rate > best_win_rate:
                    best_win_rate = win_rate
                    self._update_eval_baseline()
                    print(f"新最佳模型! 胜率: {win_rate:.1%}")
            
            # 4. 每轮迭代结束保存一个版本（轮转，最多保留5个）
            self.save_model(tag='train')
                
        final_path = get_latest_model()
        print(f"\n训练完成! 最新模型: {final_path}")
        print(f"总对弈: {self.total_games}局, 总训练步: {self.total_steps}")


class BackgroundTrainer:
    """后台训练器 - 在运行GUI时后台持续自对弈训练"""
    
    def __init__(self, trainer, n_selfplay=1, n_epochs=2, interval=5.0):
        self.trainer = trainer
        self.n_selfplay = n_selfplay
        self.n_epochs = n_epochs
        self.interval = interval  # 训练间隔(秒)
        self.running = False
        self.thread = None
        self.games_played = 0
        self.train_count = 0
        self._last_saved_at = 0
        
    def start(self):
        """启动后台训练"""
        self.running = True
        self.thread = threading.Thread(target=self._train_loop, daemon=True)
        self.thread.start()
        print("后台自对弈训练已启动!")
        
    def stop(self):
        """停止后台训练"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)
        if self.games_played > self._last_saved_at:
            path = self.trainer.save_model(tag='bg')
            self._last_saved_at = self.games_played
            print(f"后台训练已停止，已保存模型: {os.path.basename(path)}")
        print(f"后台训练已停止 (共对弈 {self.games_played} 局, 网络更新 {self.train_count} 次)")
        
    def _maybe_save_bg(self):
        """每满 BG_SAVE_INTERVAL 局保存一次"""
        if (self.games_played > 0
                and self.games_played % BG_SAVE_INTERVAL == 0
                and self.games_played > self._last_saved_at):
            path = self.trainer.save_model(tag='bg')
            self._last_saved_at = self.games_played
            print(f"  -> 已保存模型: {os.path.basename(path)}", flush=True)
        
    def _train_loop(self):
        """训练循环"""
        while self.running:
            try:
                self.trainer.collect_selfplay_data(self.n_selfplay, is_shown=False)
                self.games_played += self.n_selfplay
                
                buf = len(self.trainer.data_buffer)
                need = self.trainer.batch_size
                if buf >= need:
                    self.trainer.train(self.n_epochs, is_shown=False)
                    self.train_count += 1
                    print(f"  -> 网络更新第 {self.train_count} 次", flush=True)
                
                print(
                    f"[后台训练] 已完成 {self.games_played} 局 | "
                    f"缓冲 {buf}/{need} | 网络更新 {self.train_count} 次",
                    flush=True,
                )
                self._maybe_save_bg()
                    
            except Exception as e:
                print(f"后台训练错误: {e}", flush=True)
                
            time.sleep(self.interval)
            
    def get_status(self):
        """获取训练状态"""
        return {
            'running': self.running,
            'games_played': self.games_played,
            'train_count': self.train_count,
            'buffer_size': len(self.trainer.data_buffer),
            'batch_size': self.trainer.batch_size,
            'total_games': self.trainer.total_games,
        }

"""
蒙特卡洛树搜索 (MCTS)
结合神经网络策略-价值评估的MCTS实现
"""
import numpy as np
import math
from game import Board


class TreeNode:
    """MCTS树节点"""
    
    def __init__(self, parent=None, prior=1.0):
        self.parent = parent        # 父节点
        self.children = {}          # 子节点: {action: TreeNode}
        self.visit_count = 0        # 访问次数 N
        self.total_value = 0.0      # 累计价值 W
        self.prior = prior          # 先验概率 P (来自策略网络)
        
    def is_leaf(self):
        """是否为叶节点"""
        return len(self.children) == 0
    
    def get_value(self):
        """获取节点平均价值 Q"""
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count
    
    def select_child(self, c_puct=5.0):
        """选择UCB最大的子节点
        UCB = Q + c_puct * P * sqrt(N_parent) / (1 + N)
        """
        best_score = -float('inf')
        best_action = -1
        best_child = None
        
        sqrt_parent = math.sqrt(self.visit_count)
        
        for action, child in self.children.items():
            # UCB公式
            u = c_puct * child.prior * sqrt_parent / (1 + child.visit_count)
            q = child.get_value()
            score = q + u
            
            if score > best_score:
                best_score = score
                best_action = action
                best_child = child
                
        return best_action, best_child
    
    def expand(self, action_priors):
        """扩展节点
        action_priors: [(action, prior_prob), ...]
        """
        for action, prior in action_priors:
            if action not in self.children:
                self.children[action] = TreeNode(parent=self, prior=prior)
    
    def update(self, value):
        """更新节点值(回溯)"""
        self.visit_count += 1
        self.total_value += value
        
    def update_recursive(self, value):
        """递归更新(从叶节点到根节点)"""
        if self.parent is not None:
            # 价值取反(对手视角)
            self.parent.update_recursive(-value)
        self.update(value)
    
    def get_visit_count(self):
        return self.visit_count


class MCTS:
    """蒙特卡洛树搜索"""
    
    def __init__(self, policy_value_fn, c_puct=5.0, n_playout=400,
                 policy_value_batch_fn=None, batch_size=16):
        """
        policy_value_fn: 接受棋盘状态，返回(动作概率, 价值)
        policy_value_batch_fn: 批量推理 (states, legal_moves_list) -> (policies, values)
        c_puct: 探索常数
        n_playout: 每次搜索的模拟次数
        """
        self.policy_value_fn = policy_value_fn
        self.policy_value_batch_fn = policy_value_batch_fn
        self.batch_size = batch_size
        self.c_puct = c_puct
        self.n_playout = n_playout
        self.root = TreeNode()
        
    def _get_candidate_moves(self, board):
        """获取候选落子位置(空棋盘用全部合法位置，否则用附近位置剪枝)"""
        if not board.states:
            return board.get_legal_moves()
        return board.get_nearby_moves()
    
    def _mask_policy(self, action_probs, legal_moves):
        """对非法动作掩码并重新归一化"""
        masked = np.zeros_like(action_probs)
        masked[legal_moves] = action_probs[legal_moves]
        prob_sum = masked[legal_moves].sum()
        if prob_sum > 0:
            masked[legal_moves] /= prob_sum
        else:
            masked[legal_moves] = 1.0 / len(legal_moves)
        return masked
        
    def _select_to_leaf(self, board):
        """选择到叶节点，返回待评估项或 None(已终局处理完毕)"""
        node = self.root
        playout_moves = []
        while not node.is_leaf():
            action, node = node.select_child(self.c_puct)
            board.do_move(action)
            playout_moves.append(action)

        end, winner = board.game_end()
        if end:
            value = 0.0 if winner == -1 else (
                1.0 if winner == board.current_player else -1.0)
            node.update_recursive(-value)
            for _ in playout_moves:
                board.undo_move()
            return None

        legal_moves = self._get_candidate_moves(board)
        state = board.current_state()
        for _ in playout_moves:
            board.undo_move()
        return node, state, legal_moves

    def _process_batch(self, pending):
        """批量神经网络评估并扩展叶节点"""
        states = [item[1] for item in pending]
        legal_moves_list = [item[2] for item in pending]
        if self.policy_value_batch_fn is not None:
            probs_list, values = self.policy_value_batch_fn(states, legal_moves_list)
        else:
            probs_list, values = [], []
            for s, lm in zip(states, legal_moves_list):
                p, v = self.policy_value_fn(s, legal_moves=lm)
                probs_list.append(p)
                values.append(v)
        for (node, state, legal_moves), action_probs, value in zip(
                pending, probs_list, values):
            action_probs = self._mask_policy(action_probs, legal_moves)
            action_priors = list(zip(legal_moves, action_probs[legal_moves]))
            node.expand(action_priors)
            node.update_recursive(-value)

    def _run_playouts(self, board):
        """执行 n_playout 次模拟，批量推理降低 CPU 开销"""
        pending = []
        for i in range(self.n_playout):
            item = self._select_to_leaf(board)
            if item is not None:
                pending.append(item)
            if len(pending) >= self.batch_size or (
                    i == self.n_playout - 1 and pending):
                self._process_batch(pending)
                pending = []

    def get_move_probs(self, board, temp=1.0, is_selfplay=False):
        """获取所有动作的概率分布
        temp: 温度参数，越高越随机，越低越确定性
        is_selfplay: 是否在根节点添加Dirichlet噪声
        """
        # 自对弈时在根节点添加Dirichlet噪声
        if is_selfplay and self.root.is_leaf():
            legal_moves = self._get_candidate_moves(board)
            action_probs, _ = self.policy_value_fn(
                board.current_state(), legal_moves=legal_moves)
            action_probs = self._mask_policy(action_probs, legal_moves)
            noise = np.random.dirichlet(0.03 * np.ones(len(legal_moves)))
            blended = 0.75 * action_probs[legal_moves] + 0.25 * noise
            action_priors = list(zip(legal_moves, blended))
            self.root.expand(action_priors)
        
        self._run_playouts(board)
            
        # 根据访问次数计算动作概率
        act_visits = [(act, node.visit_count) 
                      for act, node in self.root.children.items()]
        
        if not act_visits:
            return [], []
            
        actions, visits = zip(*act_visits)
        visits = np.array(visits)
        
        if temp == 0:
            # 贪心选择
            best = np.argmax(visits)
            probs = np.zeros_like(visits, dtype=np.float32)
            probs[best] = 1.0
        else:
            # 按温度缩放
            probs = visits ** (1.0 / temp)
            probs /= probs.sum()
            
        return actions, probs
    
    def update_with_move(self, last_move):
        """在对手落子后更新搜索树(复用子树)"""
        if last_move in self.root.children:
            self.root = self.root.children[last_move]
            self.root.parent = None
        else:
            self.root = TreeNode()
    
    def reset(self):
        """重置搜索树"""
        self.root = TreeNode()


class MCTSPlayer:
    """MCTS玩家"""
    
    def __init__(self, policy_value_fn, c_puct=5.0, n_playout=400, is_selfplay=False,
                 policy_value_batch_fn=None, batch_size=16):
        self.mcts = MCTS(
            policy_value_fn, c_puct, n_playout,
            policy_value_batch_fn=policy_value_batch_fn,
            batch_size=batch_size,
        )
        self.is_selfplay = is_selfplay
        self.player = None
        
    def set_player_ind(self, p):
        self.player = p
        
    def reset_player(self):
        self.mcts.reset()
        
    def get_action(self, board, temp=1.0, return_prob=False):
        """获取动作"""
        sensible_moves = board.get_legal_moves()
        
        if len(sensible_moves) == 0:
            print("没有合法走法!")
            return -1
            
        # 棋盘几乎满了，直接随机
        if len(sensible_moves) <= 1:
            move = sensible_moves[0]
            if return_prob:
                probs = np.zeros(board.width * board.height)
                probs[move] = 1.0
                return move, probs
            return move
            
        actions, probs = self.mcts.get_move_probs(
            board, temp, is_selfplay=self.is_selfplay)
        
        if self.is_selfplay:
            # 自对弈模式: 按概率采样
            move = np.random.choice(actions, p=probs)
            self.mcts.update_with_move(move)
        else:
            # 对战模式: 选择访问次数最多的动作，复用子树
            move = actions[np.argmax(probs)]
            self.mcts.update_with_move(move)
            
        if return_prob:
            full_probs = np.zeros(board.width * board.height)
            for a, p in zip(actions, probs):
                full_probs[a] = p
            return move, full_probs
            
        return move
    
    def __str__(self):
        return f"MCTSPlayer(player={self.player})"

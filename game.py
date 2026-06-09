"""
五子棋游戏环境
19x19棋盘，黑先白后，五子连珠获胜
"""
import numpy as np


class Board:
    """五子棋棋盘"""
    
    def __init__(self, width=19, height=19, n_in_row=5):
        self.width = width
        self.height = height
        self.n_in_row = n_in_row  # 连子数
        self.states = {}  # 棋盘状态: {move: player}，move为一维索引
        self.players = [1, 2]  # 1=黑, 2=白
        
    def init_board(self, start_player=1):
        """初始化棋盘"""
        self.current_player = start_player
        self.availables = set()  # 可用位置
        self.states = {}
        self.last_move = -1
        self.move_history = []
        
        for i in range(self.height):
            for j in range(self.width):
                self.availables.add(i * self.width + j)
                
    def move_to_location(self, move):
        """将一维位置转为二维坐标"""
        h = move // self.width
        w = move % self.width
        return [h, w]
    
    def location_to_move(self, location):
        """将二维坐标转为一维位置"""
        if len(location) != 2:
            return -1
        h, w = location
        move = h * self.width + w
        if move not in self.availables:
            return -1
        return move
    
    def do_move(self, move):
        """执行落子"""
        h, w = self.move_to_location(move)
        self.states[move] = self.current_player
        self.availables.remove(move)
        self.last_move = move
        self.move_history.append(move)
        # 切换玩家
        self.current_player = (self.players[0] if self.current_player == self.players[1] 
                               else self.players[1])
    
    def undo_move(self):
        """撤销上一步落子"""
        if not self.move_history:
            return
        move = self.move_history.pop()
        del self.states[move]
        self.availables.add(move)
        self.current_player = (self.players[0] if self.current_player == self.players[1]
                               else self.players[1])
        self.last_move = self.move_history[-1] if self.move_history else -1
        
    def has_a_winner(self):
        """判断是否有胜者"""
        move = self.last_move
        if move == -1:
            return False, -1
            
        h, w = self.move_to_location(move)
        player = self.states[move]
        
        # 四个方向检查: 水平、垂直、左上-右下、右上-左下
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        
        for dh, dw in directions:
            count = 1
            # 正方向
            for step in range(1, self.n_in_row):
                nh, nw = h + dh * step, w + dw * step
                if 0 <= nh < self.height and 0 <= nw < self.width:
                    nmove = nh * self.width + nw
                    if self.states.get(nmove) == player:
                        count += 1
                    else:
                        break
                else:
                    break
            # 反方向
            for step in range(1, self.n_in_row):
                nh, nw = h - dh * step, w - dw * step
                if 0 <= nh < self.height and 0 <= nw < self.width:
                    nmove = nh * self.width + nw
                    if self.states.get(nmove) == player:
                        count += 1
                    else:
                        break
                else:
                    break
                    
            if count >= self.n_in_row:
                return True, player
                
        return False, -1
    
    def game_end(self):
        """判断游戏是否结束"""
        win, winner = self.has_a_winner()
        if win:
            return True, winner
        if len(self.availables) == 0:
            return True, -1  # 平局
        return False, -1
    
    def get_current_player(self):
        """获取当前玩家"""
        return self.current_player
    
    def current_state(self):
        """获取当前状态(4通道)用于神经网络输入
        通道0: 当前玩家的棋子
        通道1: 对手的棋子
        通道2: 最后一步落子位置
        通道3: 当前玩家标识(全1或全0)
        """
        square_state = np.zeros((4, self.width, self.height), dtype=np.float32)
        cp = self.current_player
        for move, player in self.states.items():
            if player == cp:
                square_state[0].flat[move] = 1.0
            else:
                square_state[1].flat[move] = 1.0
        if self.last_move != -1:
            square_state[2].flat[self.last_move] = 1.0
        if cp == 1:
            square_state[3][:] = 1.0
        return square_state
    
    def get_legal_moves(self):
        """获取所有合法走法"""
        return list(self.availables)
    
    def get_nearby_moves(self, distance=2):
        """获取已有棋子附近的合法位置(加速搜索)"""
        if not self.states:
            return [self.width * self.height // 2]  # 空棋盘下天元
            
        nearby = set()
        for move in self.states.keys():
            h, w = self.move_to_location(move)
            for dh in range(-distance, distance + 1):
                for dw in range(-distance, distance + 1):
                    nh, nw = h + dh, w + dw
                    if 0 <= nh < self.height and 0 <= nw < self.width:
                        nmove = nh * self.width + nw
                        if nmove in self.availables:
                            nearby.add(nmove)
        return list(nearby) if nearby else list(self.availables)


class Game:
    """五子棋游戏"""
    
    def __init__(self, board=None):
        self.board = board or Board()
        
    def graphic(self, board):
        """绘制棋盘文本"""
        width = board.width
        height = board.height
        print("   ", end="")
        for j in range(width):
            print(f"{j:3}", end="")
        print()
        
        for i in range(height):
            print(f"{i:3}", end="")
            for j in range(width):
                move = i * width + j
                p = board.states.get(move, 0)
                if p == 1:
                    print("  X", end="")
                elif p == 2:
                    print("  O", end="")
                else:
                    print("  .", end="")
            print()
            
    def start_play(self, player1, player2, start_player=1, is_shown=False):
        """开始一局对战"""
        self.board.init_board(start_player)
        p1, p2 = self.board.players
        player1.set_player_ind(p1)
        player2.set_player_ind(p2)
        players = {p1: player1, p2: player2}
        
        if is_shown:
            self.graphic(self.board)
            
        while True:
            current_player = self.board.current_player
            player_in_turn = players[current_player]
            move = player_in_turn.get_action(self.board)
            self.board.do_move(move)
            
            if is_shown:
                self.graphic(self.board)
                
            end, winner = self.board.game_end()
            if end:
                if is_shown:
                    if winner != -1:
                        print(f"玩家 {winner} 获胜!")
                    else:
                        print("平局!")
                return winner

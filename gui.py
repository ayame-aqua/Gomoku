"""
五子棋Pygame图形界面
支持人机对战、AI自对弈观战、后台训练
"""
import pygame
import sys
import os
import glob
import numpy as np
import threading
from game import Board
from network import PolicyValueNetWrapper
from mcts import MCTSPlayer
from train import Trainer, BackgroundTrainer
from model_manager import get_latest_model, save_rotating
from network import recommended_mcts_config, get_device_name

# 颜色定义
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
BROWN = (205, 170, 109)
DARK_BROWN = (139, 119, 75)
RED = (200, 50, 50)
GREEN = (50, 180, 50)
BLUE = (50, 100, 200)
GRAY = (150, 150, 150)
LIGHT_GRAY = (220, 220, 220)
YELLOW = (255, 215, 0)
DARK_RED = (180, 30, 30)
BG_COLOR = (44, 62, 80)

# 19x19标准星位
STAR_POINTS_19 = [
    (3, 3), (3, 9), (3, 15),
    (9, 3), (9, 9), (9, 15),
    (15, 3), (15, 9), (15, 15),
]


def _load_chinese_font(size):
    """加载支持中文的字体，Windows下优先从字体文件路径加载（避免SysFont枚举崩溃）"""
    win_fonts = [
        r'C:\Windows\Fonts\msyh.ttc',
        r'C:\Windows\Fonts\msyhbd.ttc',
        r'C:\Windows\Fonts\simhei.ttf',
        r'C:\Windows\Fonts\simsun.ttc',
    ]
    for path in win_fonts:
        if os.path.exists(path):
            try:
                font = pygame.font.Font(path, size)
                test = font.render('测试', True, (255, 255, 255))
                if test.get_width() > 10:
                    return font
            except (OSError, pygame.error, TypeError):
                continue
    font_names = ['Microsoft YaHei', 'SimHei', 'msyh', 'SimSun', 'Arial Unicode MS']
    for name in font_names:
        try:
            font = pygame.font.SysFont(name, size)
            test = font.render('测试', True, (255, 255, 255))
            if test.get_width() > 10:
                return font
        except (OSError, pygame.error, TypeError):
            continue
    return pygame.font.Font(None, size + 8)


class GomokuGUI:
    """五子棋GUI"""

    def __init__(self, board_width=19, board_height=19, use_gpu=True):
        pygame.init()
        self.use_gpu = use_gpu
        self.n_playout, self.mcts_batch_size = recommended_mcts_config(use_gpu)
        self.device_label = get_device_name()
        self.board_width = board_width
        self.board_height = board_height
        self.n_in_row = 5
        self.cell_size = 32
        self.margin = 28
        self.board_pixel_w = (board_width - 1) * self.cell_size
        self.board_pixel_h = (board_height - 1) * self.cell_size
        self.info_width = 280
        self.win_width = self.margin * 2 + self.board_pixel_w + self.info_width
        self.win_height = self.margin * 2 + self.board_pixel_h + 60
        self.screen = pygame.display.set_mode((self.win_width, self.win_height))
        pygame.display.set_caption("Gomoku (五子棋) - AlphaZero")
        self.font_large = _load_chinese_font(28)
        self.font_medium = _load_chinese_font(20)
        self.font_small = _load_chinese_font(16)
        self._text_cache = {}
        self.board = Board(board_width, board_height, self.n_in_row)
        self.board.init_board()
        self.board_lock = threading.Lock()
        self.game_mode = None
        self.game_over = False
        self.winner = None
        self.human_player = 1
        self.is_human_turn = True
        self.ai_thinking = False
        self.last_move = -1
        self.policy_value_net = None
        self.mcts_player = None
        self.mcts_player2 = None
        self.c_puct = 5.0
        self.trainer = None
        self.bg_trainer = None
        self.training_active = False
        self.buttons = []
        self._create_buttons()
        self.pulse_alpha = 0
        self.ai_move_thread = None
        # 模型选择对话框状态
        self.model_dialog_active = False
        self.model_list = []
        self.model_scroll = 0
        self.loaded_model_name = None

    def _render_text(self, text, font, color):
        """缓存静态文本渲染结果"""
        key = (text, id(font), color)
        if key not in self._text_cache:
            self._text_cache[key] = font.render(text, True, color)
        return self._text_cache[key]

    def _create_buttons(self):
        info_x = self.margin * 2 + self.board_pixel_w + 20
        btn_w, btn_h = 240, 40
        start_y, gap = 280, 50
        self.buttons = [
            {'text': '人机对战 (执黑)', 'rect': pygame.Rect(info_x, start_y, btn_w, btn_h), 'action': 'human_black', 'color': BLUE},
            {'text': '人机对战 (执白)', 'rect': pygame.Rect(info_x, start_y+gap, btn_w, btn_h), 'action': 'human_white', 'color': BLUE},
            {'text': 'AI vs AI 观战', 'rect': pygame.Rect(info_x, start_y+gap*2, btn_w, btn_h), 'action': 'ai_vs_ai', 'color': GREEN},
            {'text': '后台自对弈训练', 'rect': pygame.Rect(info_x, start_y+gap*3, btn_w, btn_h), 'action': 'toggle_training', 'color': DARK_RED},
            {'text': '重新开始', 'rect': pygame.Rect(info_x, start_y+gap*4, btn_w, btn_h), 'action': 'restart', 'color': GRAY},
            {'text': '加载模型', 'rect': pygame.Rect(info_x, start_y+gap*5, btn_w, btn_h), 'action': 'load_model', 'color': GRAY},
        ]

    def _init_ai(self):
        if self.policy_value_net is None:
            self.policy_value_net = PolicyValueNetWrapper(
                self.board_width, self.board_height,
                num_res_blocks=6, channels=64, use_gpu=self.use_gpu)
            latest = get_latest_model()
            if latest:
                self.policy_value_net.load_model(latest)
                self.loaded_model_name = os.path.basename(latest)
        def fn(s, legal_moves=None):
            return self.policy_value_net.policy_value(s, legal_moves=legal_moves)
        def fn_batch(states, legal_moves_list):
            return self.policy_value_net.policy_value_batch(states, legal_moves_list)
        mcts_kw = dict(
            policy_value_batch_fn=fn_batch, batch_size=self.mcts_batch_size,
        )
        if self.mcts_player is None:
            self.mcts_player = MCTSPlayer(
                fn, self.c_puct, self.n_playout, **mcts_kw)
        if self.mcts_player2 is None:
            self.mcts_player2 = MCTSPlayer(
                fn, self.c_puct, self.n_playout, **mcts_kw)

    def _pixel_to_board(self, px, py):
        x = round((px - self.margin) / self.cell_size)
        y = round((py - self.margin) / self.cell_size)
        if 0 <= x < self.board_width and 0 <= y < self.board_height:
            return x, y
        return -1, -1

    def _board_to_pixel(self, x, y):
        return self.margin + x * self.cell_size, self.margin + y * self.cell_size

    def _draw_board(self):
        self.screen.fill(BG_COLOR)
        board_rect = pygame.Rect(self.margin-20, self.margin-20, self.board_pixel_w+40, self.board_pixel_h+40)
        pygame.draw.rect(self.screen, BROWN, board_rect)
        pygame.draw.rect(self.screen, DARK_BROWN, board_rect, 2)
        for i in range(self.board_width):
            sx = self.margin
            sy = self.margin + i * self.cell_size
            pygame.draw.line(self.screen, BLACK, (sx, sy), (sx+self.board_pixel_w, sy), 1)
        for j in range(self.board_height):
            sx = self.margin + j * self.cell_size
            sy = self.margin
            pygame.draw.line(self.screen, BLACK, (sx, sy), (sx, sy+self.board_pixel_h), 1)
        for x, y in STAR_POINTS_19:
            if x < self.board_width and y < self.board_height:
                pygame.draw.circle(self.screen, BLACK, self._board_to_pixel(x, y), 4)
        for i in range(self.board_width):
            t = self._render_text(str(i), self.font_small, WHITE)
            self.screen.blit(t, (self.margin+i*self.cell_size-t.get_width()//2, self.margin-22))
            t2 = self._render_text(str(i), self.font_small, WHITE)
            self.screen.blit(t2, (self.margin-22, self.margin+i*self.cell_size-t2.get_height()//2))

    def _draw_stones(self):
        with self.board_lock:
            states = dict(self.board.states)
            last_move = self.last_move
        stone_radius = max(12, self.cell_size // 2 - 1)
        for move, player in states.items():
            h, w = move // self.board_width, move % self.board_width
            px, py = self._board_to_pixel(w, h)
            pygame.draw.circle(self.screen, (80, 80, 80), (px+2, py+2), stone_radius)
            if player == 1:
                pygame.draw.circle(self.screen, BLACK, (px, py), stone_radius)
                pygame.draw.circle(self.screen, (60, 60, 60), (px-4, py-4), stone_radius // 3)
            else:
                pygame.draw.circle(self.screen, WHITE, (px, py), stone_radius)
                pygame.draw.circle(self.screen, (230, 230, 230), (px-4, py-4), stone_radius // 3)
                pygame.draw.circle(self.screen, GRAY, (px, py), stone_radius, 1)
        if last_move != -1:
            h, w = last_move // self.board_width, last_move % self.board_width
            px, py = self._board_to_pixel(w, h)
            self.pulse_alpha = (self.pulse_alpha + 5) % 360
            alpha = int(128 + 127 * abs(np.sin(self.pulse_alpha * np.pi / 180)))
            ms = pygame.Surface((12, 12), pygame.SRCALPHA)
            pygame.draw.circle(ms, (255, 0, 0, alpha), (6, 6), 6)
            self.screen.blit(ms, (px-6, py-6))

    def _draw_info_panel(self):
        info_x = self.margin * 2 + self.board_pixel_w + 20
        self.screen.blit(self._render_text("Gomoku", self.font_large, YELLOW), (info_x, 20))
        self.screen.blit(self._render_text("五子棋 · AlphaZero 深度学习", self.font_small, LIGHT_GRAY), (info_x, 55))
        self.screen.blit(self._render_text(
            f"设备: {self.device_label} | MCTS {self.n_playout}", self.font_small, LIGHT_GRAY), (info_x, 78))
        y = 100
        if self.game_mode == 'human_vs_ai':
            mt = f"模式: 人机对战 ({'你执黑' if self.human_player==1 else '你执白'})"
        elif self.game_mode == 'ai_vs_ai':
            mt = "模式: AI vs AI"
        else:
            mt = "模式: 未选择"
        self.screen.blit(self._render_text(mt, self.font_medium, WHITE), (info_x, y))
        y += 30
        if not self.game_over:
            with self.board_lock:
                curr_player = self.board.current_player
            curr = "黑方" if curr_player == 1 else "白方"
            if self.ai_thinking:
                ct = f"当前: {curr} (AI思考中...)"
            elif self.game_mode == 'human_vs_ai' and curr_player == self.human_player:
                ct = f"当前: {curr} (你的回合)"
            else:
                ct = f"当前: {curr}"
        else:
            ct = "黑方获胜!" if self.winner == 1 else ("白方获胜!" if self.winner == 2 else "平局!")
        self.screen.blit(self._render_text(ct, self.font_medium, YELLOW if self.game_over else WHITE), (info_x, y))
        y += 30
        with self.board_lock:
            step_count = len(self.board.states)
        self.screen.blit(self._render_text(f"步数: {step_count}", self.font_small, LIGHT_GRAY), (info_x, y))
        y += 30
        if self.bg_trainer and self.bg_trainer.running:
            st = self.bg_trainer.get_status()
            self.screen.blit(self._render_text(
                f"后台训练: {st['games_played']}局 / 训练{st['train_count']}次", self.font_small, GREEN), (info_x, y))
            y += 22
            self.screen.blit(self._render_text(
                f"数据缓冲: {st['buffer_size']}/{st['batch_size']}", self.font_small, LIGHT_GRAY), (info_x, y))
        else:
            self.screen.blit(self._render_text("后台训练: 未启动 (人机对战不学习)", self.font_small, GRAY), (info_x, y))
        y += 25
        if self.policy_value_net:
            model_text = f"模型: {self.loaded_model_name or '已加载'}"
            model_color = GREEN
        else:
            model_text = "模型: 未加载"
            model_color = GRAY
        self.screen.blit(self._render_text(model_text, self.font_small, model_color), (info_x, y))
        for btn in self.buttons:
            c = GREEN if (self.training_active and btn['action'] == 'toggle_training') else btn['color']
            pygame.draw.rect(self.screen, c, btn['rect'], border_radius=8)
            pygame.draw.rect(self.screen, WHITE, btn['rect'], 2, border_radius=8)
            t = self._render_text(btn['text'], self.font_small, WHITE)
            self.screen.blit(t, t.get_rect(center=btn['rect'].center))

    def _draw_model_dialog(self):
        """绘制模型选择对话框"""
        overlay = pygame.Surface((self.win_width, self.win_height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 160))
        self.screen.blit(overlay, (0, 0))

        dialog_w, dialog_h = 420, min(500, 80 + len(self.model_list) * 36)
        dialog_x = (self.win_width - dialog_w) // 2
        dialog_y = (self.win_height - dialog_h) // 2
        dialog_rect = pygame.Rect(dialog_x, dialog_y, dialog_w, dialog_h)
        pygame.draw.rect(self.screen, (52, 73, 94), dialog_rect, border_radius=10)
        pygame.draw.rect(self.screen, YELLOW, dialog_rect, 2, border_radius=10)

        title = self._render_text("选择模型文件", self.font_medium, YELLOW)
        self.screen.blit(title, (dialog_x + 20, dialog_y + 15))

        cancel_rect = pygame.Rect(dialog_x + dialog_w - 90, dialog_y + 12, 70, 28)
        pygame.draw.rect(self.screen, DARK_RED, cancel_rect, border_radius=5)
        cancel_t = self._render_text("取消", self.font_small, WHITE)
        self.screen.blit(cancel_t, cancel_t.get_rect(center=cancel_rect.center))
        self._model_cancel_rect = cancel_rect

        list_y = dialog_y + 50
        visible_count = (dialog_h - 60) // 36
        self._model_item_rects = []
        for i, model_path in enumerate(self.model_list[self.model_scroll:self.model_scroll + visible_count]):
            item_rect = pygame.Rect(dialog_x + 15, list_y + i * 36, dialog_w - 30, 32)
            is_hover = item_rect.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(self.screen, (70, 100, 130) if is_hover else (60, 80, 100), item_rect, border_radius=5)
            name = os.path.basename(model_path)
            t = self._render_text(name, self.font_small, WHITE)
            self.screen.blit(t, (item_rect.x + 10, item_rect.y + 7))
            self._model_item_rects.append((item_rect, model_path))

        if not self.model_list:
            no_t = self._render_text("未找到模型文件 (models/*.pth)", self.font_small, LIGHT_GRAY)
            self.screen.blit(no_t, (dialog_x + 20, list_y + 20))

    def _draw_hover(self, mouse_pos):
        if self.game_over or self.ai_thinking or self.game_mode != 'human_vs_ai':
            return
        with self.board_lock:
            if self.board.current_player != self.human_player:
                return
            availables = set(self.board.availables)
        px, py = mouse_pos
        x, y = self._pixel_to_board(px, py)
        if x < 0 or y < 0:
            return
        move = y * self.board_width + x
        if move not in availables:
            return
        bx, by = self._board_to_pixel(x, y)
        stone_radius = max(12, self.cell_size // 2 - 1)
        preview = pygame.Surface((stone_radius * 2 + 2, stone_radius * 2 + 2), pygame.SRCALPHA)
        col = (0, 0, 0, 100) if self.human_player == 1 else (255, 255, 255, 100)
        pygame.draw.circle(preview, col, (stone_radius + 1, stone_radius + 1), stone_radius)
        self.screen.blit(preview, (bx - stone_radius - 1, by - stone_radius - 1))

    def _handle_click(self, pos):
        if self.model_dialog_active:
            self._handle_model_dialog_click(pos)
            return
        for btn in self.buttons:
            if btn['rect'].collidepoint(pos):
                self._handle_button(btn['action'])
                return
        if self.game_over or self.ai_thinking:
            return
        with self.board_lock:
            if self.game_mode != 'human_vs_ai' or self.board.current_player != self.human_player:
                return
        px, py = pos
        x, y = self._pixel_to_board(px, py)
        if x < 0 or y < 0:
            return
        move = y * self.board_width + x
        with self.board_lock:
            if move in self.board.availables:
                self.board.do_move(move)
                self.last_move = move
                if self.mcts_player:
                    self.mcts_player.mcts.update_with_move(move)
        self._check_game_end()
        if not self.game_over:
            self._ai_move_async()

    def _handle_model_dialog_click(self, pos):
        if hasattr(self, '_model_cancel_rect') and self._model_cancel_rect.collidepoint(pos):
            self.model_dialog_active = False
            return
        for item_rect, model_path in getattr(self, '_model_item_rects', []):
            if item_rect.collidepoint(pos):
                self._load_model_file(model_path)
                self.model_dialog_active = False
                return

    def _handle_button(self, action):
        if action == 'human_black':
            self._start_game('human_vs_ai', human_player=1)
        elif action == 'human_white':
            self._start_game('human_vs_ai', human_player=2)
        elif action == 'ai_vs_ai':
            self._start_game('ai_vs_ai')
        elif action == 'toggle_training':
            self._toggle_training()
        elif action == 'restart':
            self._restart()
        elif action == 'load_model':
            self._load_model_dialog()

    def _start_game(self, mode, human_player=1):
        self._init_ai()
        with self.board_lock:
            self.board.init_board()
            self.last_move = -1
        self.game_mode = mode
        self.game_over = False
        self.winner = None
        self.human_player = human_player
        self.mcts_player.reset_player()
        self.mcts_player2.reset_player()
        if mode == 'human_vs_ai' and human_player == 2:
            self._ai_move_async()
        elif mode == 'ai_vs_ai':
            self._ai_vs_ai_step()

    def _restart(self):
        if self.game_mode:
            self._start_game(self.game_mode, self.human_player)

    def _ai_move_async(self):
        self.ai_thinking = True
        def do_move():
            try:
                if self.game_mode == 'human_vs_ai':
                    player = self.mcts_player
                    with self.board_lock:
                        player.set_player_ind(self.board.current_player)
                        move = player.get_action(self.board, temp=0.1)
                        self.board.do_move(move)
                        self.last_move = move
                self._check_game_end()
            finally:
                self.ai_thinking = False
        self.ai_move_thread = threading.Thread(target=do_move, daemon=True)
        self.ai_move_thread.start()

    def _ai_vs_ai_step(self):
        if self.game_over or self.game_mode != 'ai_vs_ai':
            return
        self.ai_thinking = True
        def do_step():
            try:
                with self.board_lock:
                    curr_player = (self.mcts_player if self.board.current_player == 1
                                   else self.mcts_player2)
                    other_player = (self.mcts_player2 if curr_player is self.mcts_player
                                    else self.mcts_player)
                    curr_player.set_player_ind(self.board.current_player)
                    move = curr_player.get_action(self.board, temp=0.1)
                    self.board.do_move(move)
                    self.last_move = move
                    other_player.mcts.update_with_move(move)
                self._check_game_end()
                if not self.game_over:
                    pygame.time.set_timer(pygame.USEREVENT+1, 300)
            finally:
                self.ai_thinking = False
        self.ai_move_thread = threading.Thread(target=do_step, daemon=True)
        self.ai_move_thread.start()

    def _check_game_end(self):
        with self.board_lock:
            end, winner = self.board.game_end()
        if end:
            self.game_over = True
            self.winner = winner
            if (self.game_mode in ('human_vs_ai', 'ai_vs_ai')
                    and self.policy_value_net is not None):
                path = save_rotating(self.policy_value_net, tag='play', verbose=False)
                self.loaded_model_name = os.path.basename(path)
                print(f"[对局结束] 已保存模型: {self.loaded_model_name}")

    def _toggle_training(self):
        self._init_ai()
        if self.training_active:
            if self.bg_trainer:
                self.bg_trainer.stop()
            self.training_active = False
        else:
            if self.trainer is None:
                bg_playout = 200 if self.use_gpu else 50
                self.trainer = Trainer(
                    self.board_width, self.board_height,
                    n_playout=bg_playout, batch_size=64, use_gpu=self.use_gpu)
                self.trainer.policy_value_net = self.policy_value_net
            self.bg_trainer = BackgroundTrainer(self.trainer, n_selfplay=1, n_epochs=1, interval=3.0)
            self.bg_trainer.start()
            self.training_active = True

    def _load_model_dialog(self):
        self.model_list = sorted(glob.glob('models/*.pth'), key=os.path.getmtime, reverse=True)
        self.model_scroll = 0
        self.model_dialog_active = True

    def _load_model_file(self, model_path):
        self._init_ai()
        self.policy_value_net.load_model(model_path)
        self.loaded_model_name = os.path.basename(model_path)
        self.mcts_player = None
        self.mcts_player2 = None
        self._init_ai()

    def run(self):
        """主循环"""
        clock = pygame.time.Clock()
        running = True
        while running:
            mouse_pos = pygame.mouse.get_pos()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        self._handle_click(event.pos)
                elif event.type == pygame.USEREVENT+1:
                    pygame.time.set_timer(pygame.USEREVENT+1, 0)
                    if self.game_mode == 'ai_vs_ai' and not self.game_over:
                        self._ai_vs_ai_step()
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r:
                        self._restart()
                    elif event.key == pygame.K_ESCAPE:
                        if self.model_dialog_active:
                            self.model_dialog_active = False
                        else:
                            running = False
            self._draw_board()
            self._draw_stones()
            self._draw_hover(mouse_pos)
            self._draw_info_panel()
            if self.model_dialog_active:
                self._draw_model_dialog()
            pygame.display.flip()
            busy = (self.ai_thinking or self.training_active
                    or (self.last_move != -1 and not self.game_over))
            clock.tick(30 if busy else 10)
        if self.bg_trainer and self.bg_trainer.running:
            self.bg_trainer.stop()
        pygame.quit()
        sys.exit()

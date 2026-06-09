"""
Gomoku (五子棋 AI) - AlphaZero 风格
主入口文件
支持三种模式:
1. GUI 对战 (默认)
2. 纯训练模式
3. 命令行对战
"""
import argparse
import os


def run_gui(use_gpu=True):
    """启动图形界面"""
    from gui import GomokuGUI
    gui = GomokuGUI(use_gpu=use_gpu)
    gui.run()


def run_training(n_iterations=100, n_selfplay=10, n_playout=400,
                 n_epochs=5, lr=2e-3, load_model=None, use_gpu=True):
    """纯训练模式"""
    from train import Trainer
    trainer = Trainer(n_playout=n_playout, use_gpu=use_gpu)
    if load_model and os.path.exists(load_model):
        trainer.load_model(load_model)
    trainer.run_training_loop(
        n_iterations=n_iterations,
        n_selfplay_games=n_selfplay,
        n_train_epochs=n_epochs,
        lr=lr,
        is_shown=True
    )


def run_cli(use_gpu=True):
    """命令行对战模式"""
    from game import Board, Game
    from network import PolicyValueNetWrapper, recommended_mcts_config
    from mcts import MCTSPlayer
    from model_manager import get_latest_model

    n_playout, batch_size = recommended_mcts_config(use_gpu)
    board = Board()
    game = Game(board)
    net = PolicyValueNetWrapper(use_gpu=use_gpu)
    
    latest = get_latest_model()
    if latest:
        net.load_model(latest)
    
    def policy_value_fn(state, legal_moves=None):
        return net.policy_value(state, legal_moves=legal_moves)

    def policy_value_batch_fn(states, legal_moves_list):
        return net.policy_value_batch(states, legal_moves_list)

    ai_player = MCTSPlayer(
        policy_value_fn, c_puct=5.0, n_playout=n_playout,
        policy_value_batch_fn=policy_value_batch_fn, batch_size=batch_size,
    )
    ai_player.set_player_ind(2)  # AI执白
    
    board.init_board(start_player=1)  # 人类执黑先手
    print("Gomoku 命令行模式")
    print("你执黑(X), AI执白(O)")
    print("输入格式: 行 列 (如: 7 7)")
    print("=" * 40)
    
    while True:
        game.graphic(board)
        
        if board.current_player == 1:
            # 人类回合
            try:
                cmd = input("\n你的落子 (行 列): ").strip()
                if cmd.lower() == 'quit':
                    break
                parts = cmd.split()
                if len(parts) != 2:
                    print("格式错误，请输入: 行 列")
                    continue
                h, w = int(parts[0]), int(parts[1])
                move = board.location_to_move([h, w])
                if move == -1:
                    print("无效位置，请重试")
                    continue
            except (ValueError, EOFError):
                print("输入错误")
                continue
        else:
            # AI回合
            print("\nAI思考中...")
            move = ai_player.get_action(board, temp=0.1)
            h, w = board.move_to_location(move)
            print(f"AI落子: {h} {w}")
        
        board.do_move(move)
        end, winner = board.game_end()
        if end:
            game.graphic(board)
            if winner == 1:
                print("黑方(你)获胜!")
            elif winner == 2:
                print("白方(AI)获胜!")
            else:
                print("平局!")
            break


def main():
    parser = argparse.ArgumentParser(description='Gomoku (五子棋 AI) - AlphaZero 风格')
    parser.add_argument('--mode', type=str, default='gui', 
                        choices=['gui', 'train', 'cli'],
                        help='运行模式: gui(图形界面), train(训练), cli(命令行)')
    parser.add_argument('--iterations', type=int, default=100,
                        help='训练迭代次数')
    parser.add_argument('--selfplay', type=int, default=10,
                        help='每次迭代自对弈局数')
    parser.add_argument('--playout', type=int, default=400,
                        help='MCTS模拟次数')
    parser.add_argument('--epochs', type=int, default=5,
                        help='每次迭代训练轮数')
    parser.add_argument('--lr', type=float, default=2e-3,
                        help='学习率')
    parser.add_argument('--load', type=str, default=None,
                        help='加载模型路径')
    parser.add_argument('--cpu', action='store_true',
                        help='强制使用 CPU（忽略 GPU）')
    args = parser.parse_args()

    use_gpu = not args.cpu
    from network import print_device_info
    print("=" * 50)
    print("  Gomoku (五子棋 AI) - AlphaZero 风格")
    print("  深度学习 + MCTS + 自对弈训练")
    print_device_info()
    print("=" * 50)

    if args.mode == 'gui':
        run_gui(use_gpu=use_gpu)
    elif args.mode == 'train':
        run_training(
            n_iterations=args.iterations,
            n_selfplay=args.selfplay,
            n_playout=args.playout,
            n_epochs=args.epochs,
            lr=args.lr,
            load_model=args.load,
            use_gpu=use_gpu,
        )
    elif args.mode == 'cli':
        run_cli(use_gpu=use_gpu)


if __name__ == '__main__':
    main()
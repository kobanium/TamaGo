"""自己対戦実行ワーカの実装。
"""
import asyncio
import glob
import os
import random
import time
from typing import List, NoReturn
import numpy as np

from board.constant import PASS, RESIGN
from board.go_board import GoBoard, copy_board
from board.stone import Stone

from sgf.selfplay_record import SelfPlayRecord
from mcts.nneval import NNEval
from mcts.tree import MCTSTree
from mcts.tree_async import MCTSTreeAsync
from mcts.time_manager import TimeManager, TimeControl
from nn.utility import load_network
from learning_param import NN_SELFPLAY_BATCH_SIZE, SELF_PLAY_PASS_VALUE_PENALTY

# pylint: disable=R0913,R0914,R0917
def selfplay_worker(save_dir: str, model_file_path: str, index_list: List[int], \
    size: int, visits: int, use_gpu: bool) -> None:
    """自己対戦実行ワーカ。

    Args:
        save_dir (str): 棋譜ファイルを保存するディレクトリパス。
        model_file_path (str): 使用するニューラルネットワークモデルファイルパス。
        index_list (List[int]): 棋譜ファイル保存時に使用するインデックスリスト。
        size (int): 碁盤の大きさ。
        visits (int): 自己対戦実行時の探索回数。
        use_gpu (bool): GPU使用フラグ。
    """
    board = GoBoard(board_size=size, komi=7.0, check_superko=True)
    init_board = GoBoard(board_size=size, komi=7.0, check_superko=True)
    record = SelfPlayRecord(save_dir, board.coordinate)
    network = load_network(model_file_path=model_file_path, use_gpu=use_gpu)
    network.training = False

    np.random.seed(random.choice(index_list))

    mcts = MCTSTree(network, tree_size=visits * 2,
                    pass_value_penalty=SELF_PLAY_PASS_VALUE_PENALTY)
    time_manager = TimeManager(TimeControl.CONSTANT_PLAYOUT, constant_visits=visits)

    max_moves = (board.get_board_size() ** 2) * 2

    for index in index_list:
        if os.path.isfile(os.path.join(save_dir, f"{index}.sgf")):
            continue
        copy_board(board, init_board)
        color = Stone.BLACK
        winner = Stone.OUT_OF_BOARD
        record.clear()
        pass_count = 0
        never_resign = True if random.randint(1, 10) == 1 else False # pylint: disable=R1719
        is_resign = False
        score = 0.0
        for _ in range(max_moves):
            pos = mcts.generate_move_with_sequential_halving(board=board, color=color, \
                time_manager=time_manager, never_resign=never_resign)

            if pos == RESIGN:
                winner = Stone.get_opponent_color(color)
                is_resign = True
                break

            board.put_stone(pos, color)

            if pos == PASS:
                pass_count += 1
            else:
                pass_count = 0

            record.save_record(mcts.get_root(), pos, color)

            color = Stone.get_opponent_color(color)

            if pass_count == 2:
                winner = Stone.EMPTY
                break

        if pass_count == 2:
            score = board.count_score() - board.get_komi()
            if score > 0.1:
                winner = Stone.BLACK
            elif score < -0.1:
                winner = Stone.WHITE
            else:
                winner = Stone.OUT_OF_BOARD

        record.set_index(index)
        record.write_record(winner, board.get_komi(), is_resign, score)


def selfplay_worker_async(save_dir: str, model_file_path: str, index_list: List[int], \
    size: int, visits: int, use_gpu: bool) -> None:
    """並列自己対戦を実行する。

    Args:
        save_dir (str): 棋譜ファイルを保存するディレクトリパス。
        model_file_path (str): 使用するニューラルネットワークモデルファイルパス。
        index_list (List[int]): 棋譜ファイル保存時に使用するインデックスリスト。
        size (int): 碁盤の大きさ。
        visits (int): 自己対戦実行時の探索回数。
        use_gpu (bool): GPU使用フラグ。
    """
    asyncio.run(selfplay_worker_async_(save_dir, model_file_path, index_list,
                                       size, visits, use_gpu))

async def selfplay_worker_async_(save_dir: str, model_file_path: str, index_list: List[int], \
    size: int, visits: int, use_gpu: bool) -> None: #pylint: disable=R0915
    """自己対戦実行ワーカ。

    Args:
        save_dir (str): 棋譜ファイルを保存するディレクトリパス。
        model_file_path (str): 使用するニューラルネットワークモデルファイルパス。
        index_list (List[int]): 棋譜ファイル保存時に使用するインデックスリスト。
        size (int): 碁盤の大きさ。
        visits (int): 自己対戦実行時の探索回数。
        use_gpu (bool): GPU使用フラグ。
    """
    network = load_network(model_file_path=model_file_path, use_gpu=use_gpu)
    network.training = False
    nneval = NNEval(network, NN_SELFPLAY_BATCH_SIZE)

    async def run_one(fut: asyncio.Future, nneval: NNEval, index: int):

        board = GoBoard(board_size=size, komi=7.0, check_superko=True)
        init_board = GoBoard(board_size=size, komi=7.0, check_superko=True)
        record = SelfPlayRecord(save_dir, board.coordinate)

        np.random.seed(random.choice(index_list))

        mcts = MCTSTreeAsync(nneval, tree_size=visits * 2,
                             pass_value_penalty=SELF_PLAY_PASS_VALUE_PENALTY)
        time_manager = TimeManager(TimeControl.CONSTANT_PLAYOUT, constant_visits=visits)

        max_moves = (board.get_board_size() ** 2) * 2

        if os.path.isfile(os.path.join(save_dir, f"{index}.sgf")):
            fut.set_result(False)
            return

        copy_board(board, init_board)
        color = Stone.BLACK
        winner = Stone.OUT_OF_BOARD
        record.clear()
        pass_count = 0
        never_resign = True if random.randint(1, 10) == 1 else False # pylint: disable=R1719
        is_resign = False
        score = 0.0
        for _ in range(max_moves):
            pos = await mcts.generate_move_with_sequential_halving(board=board, color=color,
                time_manager=time_manager, never_resign=never_resign)

            if pos == RESIGN:
                winner = Stone.get_opponent_color(color)
                is_resign = True
                break

            board.put_stone(pos, color)

            if pos == PASS:
                pass_count += 1
            else:
                pass_count = 0

            record.save_record(mcts.get_root(), pos, color)

            color = Stone.get_opponent_color(color)

            if pass_count == 2:
                winner = Stone.EMPTY
                break

        if pass_count == 2:
            score = board.count_score() - board.get_komi()
            if score > 0.1:
                winner = Stone.BLACK
            elif score < -0.1:
                winner = Stone.WHITE
            else:
                winner = Stone.OUT_OF_BOARD

        record.set_index(index)
        record.write_record(winner, board.get_komi(), is_resign, score)
        fut.set_result(True)

    async def eval_nn(nneval: NNEval, stop_event: asyncio.Event):
        """NNEvalのミニバッチ処理を非同期で実行する。"""
        while not stop_event.is_set():
            nneval.process_mini_batch()
            if nneval.batch_queue.qsize() < nneval.batch_size:
                await asyncio.sleep(0.1)

    stop_event = asyncio.Event()
    eval_task = asyncio.create_task(eval_nn(nneval, stop_event))

    loop = asyncio.get_running_loop()
    games = []

    for index in index_list:
        fut = loop.create_future()
        asyncio.create_task(run_one(fut, nneval, index))
        games.append(fut)

        if len(games) >= NN_SELFPLAY_BATCH_SIZE * 10:
            asyncio.gather(*games)
            games = []

    await asyncio.gather(*games)

    stop_event.set()
    await eval_task


def display_selfplay_progress_worker(save_dir: str, num_data: int) -> NoReturn:
    """自己対戦の進捗を表示する。

    Args:
        save_dir (str): 生成した棋譜ファイルが保存されるディレクトリのパス。
    """
    start_time = time.time()
    while True:
        time.sleep(60)
        current_num_data = len(glob.glob(os.path.join(save_dir, "*.sgf")))
        current_time = time.time()
        msg = f"Generating {current_num_data:5d}/{num_data:5d} games "
        msg += f"({3600 * current_num_data / (current_time - start_time):.2f} games/hour)."
        print(msg)

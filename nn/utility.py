"""深層学習に関するユーティリティ。
"""
from typing import (
    Dict, List, Mapping, NamedTuple, Protocol, Tuple
)
import math
import re
import time
import torch
import numpy as np

from common.print_console import print_err
from nn.network.dual_net import DualNet


class GoNet(Protocol):
    """ニューラルネットワークのプロトコルクラス。
    """
    def inference(self, input_plane: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """推論を実行する。

        Args:
            input_plane (np.ndarray) : ニューラルネットワークの入力データ。
        """

    def inference_with_policy_logits(self, input_plane: np.ndarray) \
        -> Tuple[np.ndarray, np.ndarray]:
        """推論を実行する。ただしPolicyの出力はSoftmax関数を通さない。

        Args:
            input_plane (np.ndarray) : ニューラルネットワークの入力データ。
        """


class NetworkConfig(NamedTuple):
    """ニューラルネットワークの構成。"""
    board_size: int
    filters: int
    blocks: int


def get_torch_device(use_gpu: bool) -> torch.device:
    """torch.deviceを取得する。

    Args:
        use_gpu (bool): GPU使用フラグ。

    Returns:
        torch.device: デバイス情報。
    """
    if use_gpu:
        torch.cuda.set_device(0)
        return torch.device("cuda")
    return torch.device("cpu")


def _calculate_losses(loss: Dict[str, float], iteration: int) \
    -> Tuple[float, float, float]:
    """各種損失関数値を算出する。

    Args:
        loss (Dict[str, float]): 損失関数値の情報。
        iteration (int): イテレーション数。

    Returns:
        Tuple[float, float, float]: Total loss, Policy loss, Value loss。
    """
    return loss["loss"] / iteration, loss["policy"] / iteration, \
        loss["value"] / iteration



def print_learning_process(loss_data: Dict[str, float], epoch: int, index: int, \
    iteration: int, start_time: float) -> None:
    """学習経過情報を表示する。

    Args:
        loss_data (Dict[str]): 損失関数値の情報。
        epoch (int): 学習エポック数。
        index (int): データセットインデックス。
        iteration (int): バッチサイズの学習イテレーション数。
        start_time (float): 学習開始時間。
    """
    loss, policy_loss, value_loss = _calculate_losses(loss_data, iteration)
    training_time = time.time() - start_time

    print_err(f"epoch {epoch}, data-{index} : loss = {loss:.6f}, time = {training_time:.3f} seconds.")
    print_err(f"\tpolicy loss : {policy_loss:.6f}")
    print_err(f"\tvalue loss  : {value_loss:.6f}")


def print_evaluation_information(loss_data: Dict[str, float], epoch: int, \
    iteration: int, start_time: float) -> None:
    """テストデータの評価情報を表示する。

    Args:
        loss_data (Dict[str, float]): 損失関数値の情報。
        epoch (int): 学習エポック数。
        iteration (int): テストイテレーション数。
        start_time (float): 評価開始時間。
    """
    loss, policy_loss, value_loss = _calculate_losses(loss_data, iteration)
    testing_time = time.time() - start_time

    print_err(f"Test {epoch} : loss = {loss:.6f}, time = {testing_time:.3f} seconds.")
    print_err(f"\tpolicy loss : {policy_loss:.6f}")
    print_err(f"\tvalue loss  : {value_loss:.6f}")


def save_model(network: torch.nn.Module, path: str) -> None:
    """ニューラルネットワークのパラメータを保存する。

    Args:
        network (torch.nnModel): ニューラルネットワークのモデル。
        path (str): パラメータファイルパス。
    """
    torch.save(network.to("cpu").state_dict(), path)


def load_data_set(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """学習データセットを読み込む。

    Args:
        path (str): データセットのファイルパス。

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: 入力データ、Policy、Value。
    """
    data = np.load(path)
    perm = np.random.permutation(len(data["value"]))
    return data["input"][perm], data["policy"][perm].astype(np.float32), \
        data["value"][perm].astype(np.int64)


def split_train_test_set(file_list: List[str], train_data_ratio: float) \
    -> Tuple[List[str], List[str]]:
    """学習に使用するデータと検証に使用するデータファイルを分割する。

    Args:
        file_list (List[str]): 学習に使用するnpzファイルリスト。
        train_data_ratio (float): 学習に使用するデータの割合。

    Returns:
        Tuple[List[str], List[str]]: 学習データセットと検証データセット。
    """
    train_data_set = file_list[:int(len(file_list) * train_data_ratio)]
    test_data_set = file_list[int(len(file_list) * train_data_ratio):]

    print(f"Training data set : {train_data_set}")
    print(f"Testing data set  : {test_data_set}")

    return train_data_set, test_data_set


def apply_softmax(logits: np.ndarray) -> np.ndarray:
    """Softmax関数を適用する。

    Args:
        logits (np.ndarray): Softmax関数の入力値。

    Returns:
        np.ndarray: Softmax関数適用後の値。
    """
    shift_exp = np.exp(logits - np.max(logits))

    return shift_exp / np.sum(shift_exp)


def load_network(model_file_path: str, use_gpu: bool) -> DualNet:
    """ニューラルネットワークをロードして取得する。

    Args:
        model_file_path (str): ニューラルネットワークのパラメータファイルパス。
        use_gpu (bool): GPU使用フラグ。

    Returns:
        DualNet: パラメータロード済みのニューラルネットワーク。
    """
    device = get_torch_device(use_gpu=use_gpu)

    network = restore_network(model_file_path, device)

    network.eval()

    torch.set_grad_enabled(False)

    return network


def get_network_config(state_dict: Mapping[str, torch.Tensor]) -> NetworkConfig:
    """モデルのパラメータからネットワーク構成を取得する。

    Args:
        state_dict (Mapping[str, torch.Tensor]): ニュラールネットワークパラメータ辞書。

    Returns:
        NetworkConfig: ニューラルネットワークパラメータ構成。
    """
    # フィルタ数の取得
    conv_weight = state_dict["conv_layer.weight"]
    filters = conv_weight.shape[0]

    # Residual Blocks数の取得
    block_indices = {
        int(match.group(1))
        for name in state_dict
        if (match := re.fullmatch(
            r"blocks\.(\d+)\.conv1\.weight", name
        ))
    }

    blocks = len(block_indices)

    if block_indices != set(range(blocks)):
        raise ValueError(
            f"Invalid residual block indices: {block_indices}"
        )

    # 碁盤サイズの取得
    policy_weight = state_dict["policy_head.fc_layer.weight"]
    num_points = policy_weight.shape[0] - 1

    board_size = math.isqrt(num_points)

    if board_size ** 2 != num_points:
        raise ValueError("Invalid policy output size.")

    return NetworkConfig(board_size=board_size, filters=filters, blocks=blocks)


def restore_network(model_file_path: str, device: torch.device) -> DualNet:
    """ニューラルネットワークをモデルファイルから復元する。

    Args:
        model_file_path (str): ニューラルネットワークモデルファイルパス。
        device (torch.device): ニューラルネットワーク実行デバイス。

    Returns:
        DualNet: ニューラルネットワークのインスタンス。
    """
    state_dict = torch.load(model_file_path, map_location="cpu", weights_only=True)

    config = get_network_config(state_dict)

    network = DualNet(device=device, board_size=config.board_size, filters=config.filters, blocks=config.blocks)

    network.load_state_dict(state_dict, strict=True)

    return network.to(device)

# 關於強化學習

此教程是關於如何使用 TamaGo 的 Gumbel AlphaZero 強化學習系統。

# 前置作業

GNU Go 將會被用於確認自對戰的最終結果，它並不是必須的，但依然建議安裝下載，因為 TamaGo 本身對的自對戰的判斷有點不準確。

在 Ubuntu 上安裝 GNU Go 請輸入

~~~
apt install gnugo
~~~

# 使用的參數

強化學習的參數定義在 [learning_param.py](../../learning_param.py)。

| 選項 | 描述 | 預設值 | 備註 |
| --- | --- | --- | --- |
| RL_LEARNING_RATE | 強化學習使用的學習率 | 0.01 | 學習到一定程度後，可以調降學習率繼續訓練。 |
| BATCH_SIZE | 強化學習使用的 batch size | 256 | 如果 GPU 記憶體不夠，請使用較小的值。 |
| MOMENTUM | 優化器使用的 Momentum 參數 | 0.9 | 基本上不需要修改 |
| WEIGHT_DECAY | 優化器使用的 weight decay 參數 | 1e-4 (0.0001) | 基本上不需要修改  |
| DATA_SET_SIZE | 每個 npz 檔案包含的資料個數 | BATCH_SIZE * 4000 | 請根據記憶體大小修改 |
| RL_VALUE_WEIGHT | value loss 相對於 policy loss 的平衡參數 | 1.0 | 必須大於 0.0 |
| SELF_PLAY_VISITS | 每手棋使用的訪問數 | 16 | 必須大於 2 |
| NUM_SELF_PLAY_WORKERS | 自對戰使用的 worker 數 | 4 | 請根據自身的 CPU 改變參數 |
| NUM_SELF_PLAY_GAMES | 每回合自對戰的盤數 | 10000 | 數值太小容易學習到錯誤下法 |
| NN_SELFPLAY_BATCH_SIZE | 非同步推論的批次大小 | 64 | 僅用於非同步自對戰。 |
| SELF_PLAY_PASS_VALUE_PENALTY | 從停一手的 Q 值扣除的數值 | 0.1 | 設為 0 可停用。 |

# 網路結構的定義

下列 4 個檔案定義網路結構

| 檔案 | 定義 |
| --- | --- |
| [nn/network/dual_net.py](../../nn/network/dual_net.py) | 定義整體網路 |
| [nn/network/res_block.py](../../nn/network/res_block.py) | 定義 Residual Block |
| [nn/network/head/policy_head.py](../../nn/network/head/policy_head.py) | 定義 Policy Head |
| [nn/network/head/value_head.py](../../nn/network/head/value_head.py) | 定義 Value Head |

新模型採用 `DualNet` 的預設值（64 個濾波器、6 個殘差區塊）。若要變更新模型的結構，請修改 `nn/network/dual_net.py` 中建構子的 `filters` 和 `blocks` 預設值。載入現有模型時，程式會從權重自動判斷結構。自對戰與訓練的 `--size` 必須符合模型的棋盤大小。

# TamaGo 的強化學習步驟

請通過以下順序執行 TamaGo 的強化學習

1. 使用已有的網路進行自對戰產生棋譜（[selfplay_main.py](../../selfplay_main.py)）
2. 用 GNU Go 確認並調整棋譜的勝負結果（可選）
3. 用棋譜和當前網路訓練新的權重（[selfplay_main.py](../../selfplay_main.py)）
4. 重複 1-3 過程

可以直接用 [pipeline.sh](../../pipeline.sh) 執行整個過程。

首次自對戰時，若沒有 `model/rl-model.bin`，程式會自動儲存隨機初始化的模型，供所有工作程序及第一輪訓練共用。若要使用現有模型，請先將它放在該路徑。若只剩下 `model/rl-state.ckpt`，請先還原對應的模型。

## 執行強化學習流程

請在 TamaGo 根目錄執行。每輪依序進行自對戰、選用的終局判定及訓練。任一步驟失敗時，腳本就會停止。

使用預設值執行 100 輪

```sh
sh pipeline.sh
```

使用 CPU 執行一輪並略過 GNU Go

```sh
ROUNDS=1 USE_GPU=false USE_GNUGO=false sh pipeline.sh
```

| 環境變數 | 預設值 | 說明 |
|---|---|---|
| `ROUNDS` | `100` | 執行輪數，請指定正整數。 |
| `USE_GPU` | `true` | 設為 `false` 時，自對戰與訓練都使用 CPU。 |
| `USE_GNUGO` | `auto` | `auto` 僅在能找到 `gnugo` 時修正結果。`true` 要求安裝 GNU Go，`false` 略過修正。 |

### 手動執行各步驟

若不使用 GNU Go，請略過第二行。

```bash
python selfplay_main.py --save-dir archive --model model/rl-model.bin
python get_final_status.py
python train.py --rl true --kifu-dir archive
```

若只使用 CPU，請在第一行和第三行加上 `--use-gpu false`。訓練會更新 `model/rl-model.bin`，並將優化器狀態儲存到 `model/rl-state.ckpt`。

## 自對戰的參數選項([selfplay_main.py](../../selfplay_main.py))

| 選項 | 描述 | 設定範例 | 預設值 | 備註 |
| --- | --- | --- | --- | --- |
| `--save-dir` | 儲存自對戰棋譜的路徑 | save_dir | archive | |
| `--process` | 自對戰的 worker 數 | 2 | NUM_SELF_PLAY_WORKERS | |
| `--num-data` | 每回合自對戰的盤數 | 5000 | NUM_SELF_PLAY_GAMES | |
| `--size` | 棋盤大小 | 9 | 9 | |
| `--use-gpu` | 是否使用 GPU | true | true | 數值 True 或 False |
| `--visits` | 每手棋的搜尋次數（至少 2 次） | 100 | SELF_PLAY_VISITS | 預設為 16 次。 |
| `--model` |  權重存放的路徑 | model/rl-model.bin | model/rl-model.bin | |
| `--async-mode` | 啟用非同步批次推論 | true | true | 設為 false 可切換為同步模式。 |

## 自對戰搜尋設定

`--process` 設定工作程序數量上限（預設為 4）。每局配置的搜尋樹節點數為 `--visits` 的兩倍，預設為 32 個節點。非同步模式會在同一程序內合併多局的推論請求，同步模式則逐局執行。

兩種模式都會在選擇落子和計算訓練目標（Improved Policy）時，從停一手的補全 Q 值扣除 `SELF_PLAY_PASS_VALUE_PENALTY`。這不會改變累積的 Value 或 Mixed Value。`--noise` 僅適用於 GTP 引擎。

## 訓練時的參數選項([train.py](../../train.py))

| 選項 | 描述 | 設定範例 | 預設值 | 備註 |
| --- | --- | --- | --- | --- |
| `--kifu-dir` | 自對戰編號目錄的上層路徑 | archive | None | 與 `--save-dir` 一致。 |
| `--size` | 棋盤大小 | 9 | 9 |  |
| `--use-gpu` | 是否使用 GPU | true | true |  true 或是 false. |
| `--rl` | 啟用強化學習 | true | false | 強化學習請指定 `true`。 |
| `--window-size` | 目標棋譜數 | 500000 | 300000 | 由最新的編號開始整批讀取，總數可能超過指定值。 |


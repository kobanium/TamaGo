# 強化学習について
TamaGoはニューラルネットワークを使用したGumbel AlphaZero方式の強化学習をサポートしています。

# 強化学習の前提条件
強化学習実行時にはTamaGo以外に自己対戦の対局結果を補正するためにGNUGoを利用します。  
GNUGoを利用しなくても強化学習は進むため、GNUGoのインストールはオプショナルとしていますが、TamaGoの終局時の地合判定が非常に雑なため、GNUGoの使用を推奨します。  

GNUGoのインストール方法はUbuntuであれば下記コマンドを実行するだけです。
~~~
apt install gnugo
~~~

# 強化学習で使用するハイパーパラメータの定義
強化学習で使用するハイパーパラメータは[learning_param.py](../../learning_param.py)に定義してあります。

| パラメータ | 概要 | 設定値の例 | 備考 |
| --- | --- | --- | --- |
| RL_LEARNING_RATE | 強化学習で使用する学習率 | 0.01 | 学習がある程度進んだ時に小さな値に変更すると良いです。 |
| BATCH_SIZE | 学習時のミニバッチサイズ | 256 | GPUメモリが小さい場合はこの値を小さめに設定してください。 |
| MOMENTUM | 学習器のモーメンタムパラメータ | 0.9 | 基本的に変更する必要はありません。 |
| WEIGHT_DECAY | L2正則化の重み | 1e-4 (0.0001) | 基本的に変更する必要はありませんが、過学習している場合は大きめの値を設定すると解消する場合があります。 |
| DATA_SET_SIZE | npzファイル1つに格納するデータ数 | BATCH_SIZE * 4000 | メモリサイズに合わせて値を変更してください。 |
| RL_VALUE_WEIGHT | Policyのlossに対するValueのlossの重み | 1.0 | 0.0以上の値を設定してください。値を大きくし過ぎるとValueを過学習する傾向にあります。 |
| SELF_PLAY_VISITS | 自己対戦時の1手あたりの探索回数 | 16 | 2以上の値を設定してください。値を大きくすると棋譜の質は向上しますが、棋譜の生成速度は低下します。 |
| NUM_SELF_PLAY_WORKERS | 自己対戦実行ワーカ数 | 4 | CPUやメモリに合わせて数を変更してください。 |
| NUM_SELF_PLAY_GAMES | 1回の自己対戦ワーカ実行で生成する棋譜の数 | 10000 | 小さい値を設定すると過学習しやすくなります。 |
| NN_SELFPLAY_BATCH_SIZE | 自己対戦の非同期推論で用いるバッチサイズ | 64 | 大きくするとGPUの効率は上がりますが、レイテンシやメモリ使用量が増えます。 |
| SELF_PLAY_PASS_VALUE_PENALTY | パスのQ値から差し引く値 | 0.1 | 0で補正を無効化します。 |

学習がうまく進むことを確認しているパラメータのため、試行錯誤する際は最初は設定値そのまま利用し、徐々に値を変更して学習状況を確認してください。

# ニューラルネットワークの定義
ニューラルネットワークの定義は下記4ファイルを使用して定義しています。
| ファイル | 定義内容 |
| --- | --- |
| [nn/network/dual_net.py](../../nn/network/dual_net.py) | ニューラルネットワーク全体の定義 |
| [nn/network/res_block.py](../../nn/network/res_block.py) | Residual Blockの定義 |
| [nn/network/head/policy_head.py](../../nn/network/head/policy_head.py) | Policy Headの定義 |
| [nn/network/head/value_head.py](../../nn/network/head/value_head.py) | Value Headの定義 |

新規モデルは `DualNet` の既定値（64フィルタ、残差ブロック6個）で作成します。新規学習の構成を変更する場合は、`nn/network/dual_net.py` のコンストラクタ引数 `filters` と `blocks` の既定値を変更してください。既存モデルの読み込み時は、重みから構成を自動判定します。自己対戦と学習の `--size` はモデルの盤サイズに合わせてください。

# TamaGoの強化学習のプロセス
TamaGoの強化学習パイプラインは以下の順番で実行されます。
1. 既存のニューラルネットワークのモデルを利用し、指定した数だけ自己対局を実行する。([selfplay_main.py](../../selfplay_main.py)の実行)
2. 自己対戦の結果をGNUGoの判定で補正する。(オプショナル)
3. 自己対戦で生成した棋譜ファイルを使用してニューラルネットワークの学習を実行する。([train.py](../../train.py)の実行)
4. 1〜3を繰り返す。

強化学習パイプラインは[pipeline.sh](../../pipeline.sh)に定義しています。

初回の自己対戦では、`model/rl-model.bin` がなければランダムに初期化したモデルを自動保存し、全ワーカと最初の学習で共有します。既存のモデルから始める場合は、このパスに配置してください。`model/rl-state.ckpt` だけが残っている場合は、対応するモデルを復元してください。

## パイプラインの実行

TamaGoのホームディレクトリで実行します。各回で自己対戦、任意の終局判定、学習を順に実行し、いずれかが失敗すると停止します。

既定の設定で100回実行する場合

```sh
sh pipeline.sh
```

CPUでGNU Goを使わずに1回実行する場合

```sh
ROUNDS=1 USE_GPU=false USE_GNUGO=false sh pipeline.sh
```

| 環境変数 | 既定値 | 説明 |
|---|---|---|
| `ROUNDS` | `100` | 繰り返し回数。1以上の整数を指定します。 |
| `USE_GPU` | `true` | 自己対戦と学習の両方に適用します。`false` でCPUを使います。 |
| `USE_GNUGO` | `auto` | `auto` は `gnugo` が見つかるときだけ補正します。`true` は必須、`false` は補正を省略します。 |

### 各ステップを手動で実行する場合

GNU Goを使わない場合は2行目を省略してください。

```bash
python selfplay_main.py --save-dir archive --model model/rl-model.bin
python get_final_status.py
python train.py --rl true --kifu-dir archive
```

CPUのみで実行する場合は1行目と3行目に `--use-gpu false` を追加します。学習後は `model/rl-model.bin` が更新され、オプティマイザの状態が `model/rl-state.ckpt` に保存されます。

## 自己対戦実行スクリプト([selfplay_main.py](../../selfplay_main.py))のコマンドラインオプション

| オプション | 概要 | 設定する値の例 | デフォルト値 | 備考 |
| --- | --- | --- | --- | --- |
| `--save-dir` | 自己対戦で生成したSGFファイルを保存するディレクトリパス | save_dir | archive | |
| `--process` | 自己対戦実行ワーカ数 | 2 | NUM_SELF_PLAY_WORKERS | |
| `--num-data` | 1回の学習するごとに生成する棋譜の数 | 5000 | NUM_SELF_PLAY_GAMES | |
| `--size` | 碁盤のサイズ | 9 | 9 | |
| `--use-gpu` | GPU使用フラグ | true | true | GPUを使用して自己対戦を実行する設定のフラグ。trueかfalseで指定 |
| `--visits` | 1手あたりの探索回数（2以上の整数） | 100 | SELF_PLAY_VISITS | 初期値は16回です。 |
| `--model` | 使用するネットワークパラメータファイル | model/rl-model.bin | model/rl-model.bin | |
| `--async-mode` | 非同期モードで自己対戦しNN推論をバッチ化する | true | true | GPUを利用する場合に効果的です。trueかfalseで指定。 |

## 自己対戦の探索設定

`--process` でワーカ数の上限を指定します（初期値は4）。各対局の探索木には `--visits` の2倍のノードを確保します。初期設定の16回探索では1局あたり32ノードです。

- `--async-mode true`（初期設定）では、各ワーカが複数の対局の推論要求をまとめて処理します。[learning_param.py](../../learning_param.py) の `NN_SELFPLAY_BATCH_SIZE`（初期値は64）で推論のバッチサイズを設定し、各ワーカはその10倍を上限に同時対局します。
- `--async-mode false` では、各ワーカが1局ずつ処理します。対局内の推論には [mcts/constant.py](../../mcts/constant.py) の `NN_BATCH_SIZE` を使います。

どちらのモードでも、[Gumbel探索](../../mcts/node.py)で着手を選ぶときと教師方策（Improved Policy）を計算するときに、パスの補完済みQ値から `SELF_PLAY_PASS_VALUE_PENALTY` を差し引きます。ノードに蓄積したValueやMixed Valueは変わりません。補正を無効にするには値を0に設定します。GTPエンジン用の `--noise` は自己対戦では指定できません。

## 強化学習実行スクリプト([train.py](../../train.py))のコマンドラインオプション

| オプション | 概要 | 設定する値の例 | デフォルト値 | 備考 |
| --- | --- | --- | --- | --- |
| `--kifu-dir` | 自己対戦の番号付きディレクトリを格納する親ディレクトリ | archive | None | 自己対戦の `--save-dir` に合わせます。 |
| `--size` | 碁盤の大きさの指定 | 5 | 9 | 教師データとして使用するSGFファイルのSZタグの値と一致させてください |
| `--use-gpu` | GPU使用フラグ | true | true | GPUを使用して学習する設定のフラグ。trueかfalseで指定 |
| `--rl` | 強化学習の有効化 | true | false | 強化学習では `true` を指定します。 |
| `--window-size` | 学習に使う棋譜数の目安 | 500000 | 300000 | 番号の大きい順にディレクトリ単位で選ぶため、指定数を超えることがあります。 |

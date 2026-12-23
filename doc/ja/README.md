# TamaGo
TamaGoはPythonで実装された囲碁の思考エンジンです。  
SGF形式の棋譜ファイルを利用した教師あり学習、Gumbel AlphaZero方式の強化学習をお試しできるプログラムとなっています。  
学習したニューラルネットワークのモデルを使用したモンテカルロ木探索による着手生成ができます。  
Python 3.11, 3.12, 3.13で動作確認をしています。

* [使用する前提パッケージ](#requirements)
* [セットアップ手順](#installation)
* [思考エンジンとしての使い方](#how-to-execute-gtp-engine)
* [教師あり学習の実行](#how-to-execute-supervised-learning)
* [強化学習の実行](#how-to-execute-reinforcement-learning)
* [GTP](#gtp-extension-command)
* [探索木の可視化](#tree-visualization)
* [ライセンス](#license)

# Requirements
| パッケージ | 最低バージョン | 用途 |
|---|---|---|
| `click` | 6.7 | コマンドライン引数の処理 |
| `numpy` | 1.20.0 | 数値計算 |
| `torch` | 2.3.0 | ニューラルネットワークの学習と推論 |
| `graphviz` | 0.19.1 | 探索木の可視化 |
| `matplotlib` | 3.7.5 | 探索木の可視化 |

# Installation
Python 3.11以降が使える環境で下記コマンドで前提パッケージをインストールします。
```
python -m pip install -r requirements.txt
```
CPUのみでも動作しますが、学習を実行する場合はGPUを使えるようセットアップすることをお勧めします。

# How to execute GTP engine
GTP対応のGUI (GoGui, Sabaki, Lizzieなど) を使用する場合は下記コマンドで思考エンジンとして使用できます。
```
python main.py
```
コマンドラインオプションとしては下記のものがあるので必要に応じて設定してください。コマンドラインオプションはclickを使用して実装しています。

| オプション | 概要 | 設定する値 | 設定値の例 | デフォルト値 | 備考 |
|---|---|---|---|---|---|
| `--size` | 碁盤のサイズ | 2以上BOARD_SIZE以下 | 9 | BOARD_SIZE | BOARD_SIZEはboard/constant.pyに定義してあります。|
| `--superko` | 超劫ルールの有効化 | true または false | true | false | Positional super koのみ対応しています。|
| `--model` | 学習済みモデル | ファイルパス | model/sl-model.bin | model/model.bin | 相対パスの基準はTamaGoのホームディレクトリです。 |
| `--use-gpu` | GPU使用フラグ | true または false | true | false | |
| `--policy-move` | Policyの分布に従って着手するフラグ | true または false | true | false | Policyのみの強さを確認するときに使用します。 |
| `--sequential-halving` | Sequential Halving applied to treesの探索手法で探索するフラグ | true または false | true | false | 自己対戦時に使う探索なので、基本的にデバッグ用です。 |
| `--visits` | 1手あたりの探索回数 | 1以上の整数 | 1000 | 1000 | --strict-visitsオプション、--const-timeオプション、または--timeオプションの指定があるときは本オプションを無視します。 |
| `--strict-visits` | --visitsと同様だが、途中で最善手が確定しても探索を打ち切らない | 1以上の整数 | 1000 | None | --const-timeオプション、または--timeオプションの指定があるときは本オプションを無視します。 |
| `--const-time` | 1手あたりの探索時間 (秒) | 0より大きい実数 | 10.0 |  | --timeオプションの指定があるときは本オプションを無視します。 |
| `--time` | 持ち時間 (秒) | 0より大きい実数 | 600.0 | | |
| `--batch-size` | 探索時のニューラルネットワークのミニバッチサイズ | 1以上の整数 | 13 | NN_BATCH_SIZE | NN_BATCH_SIZEはmcts/constant.pyに定義してあります。 |
| `--tree-size` | 探索木を構成するノードの最大数 | 1以上の整数 | 100000| MCTS_TREE_SIZE | MCTS_TREE_SIZEはmcts/constant.pyに定義してあります。 |
| `--cgos-mode` | 石を打ち上げるまでパスを抑制するフラグ | true または false | true | false | |
| `--komi` | コミの設定 | 実数 | 7.5 | 7.0 | |
| `--noise` | 探索のルートノードでDirichlet Noiseを加えるフラグ | true または false | true | false | Policyに対して25%の割合でノイズを混合します。 |
| `--animation-pv-wait` | MCTSアニメーションの系列ごとの待機時間（秒） | 実数 | 0.5 | -1.0 | lz-analyze使用時に適用します。 |
| `--animation-move-wait` | MCTSアニメーションの着手ごとの待機時間（秒） | 実数 | 0.1 | -1.0 | lz-analyze使用時に適用します。 |

## プログラムの実行例は下記のとおりです
1) 碁盤のサイズを5、model/model.binを学習済みモデルとして使用し、GPUを使用せずに実行するケース
```
python main.py --size 5 --model model/model.bin --use-gpu false
```
2) 超劫を着手禁止にするケース
```
python main.py --superko true
```
3) model/sl-model.binを学習済みモデルとして使用し、Policyの分布に従って着手を生成するケース
```
python main.py --model model/sl-model.bin --policy-move true
```
4) 持ち時間を10分にするケース
```
python main.py --time 600
```
5) 1手あたりの探索回数を500にするケース
```
python main.py --visits 500
```
6) 1手あたりの探索時間を10秒にするケース
```
python main.py --const-time 10.0
```
7) CGOSの9路盤で動かすケース
```
python main.py --model model/sl-model.bin --use-gpu true --cgos-mode true --superko true --batch-size 13 --time 600 --komi 7 --tree-size 200000
```
8) 探索のルートノードにDirichlet Noiseを加えて着手を生成するケース
```bash
python main.py --model model/model.bin --noise true --visits 1000
```

着手に多様性を持たせたい場合に使います。ルートノードでのみ、正規化したPolicy $P$ にDirichlet Noise $\eta$ を混合します。

$$
P'(a) = 0.75P(a) + 0.25\eta(a), \qquad
\eta \sim \operatorname{Dirichlet}(\alpha,\ldots,\alpha)
$$

各候補手のパラメータは $\alpha = 0.03 \times 361 / \mathrm{BOARD\_SIZE}^2$ です。計算には `board/constant.py` の `BOARD_SIZE` を使います。

## 学習済みモデルファイルについて
学習済みのモデルファイルについては[こちら](https://github.com/kobanium/TamaGo/releases)から取得してください。modelフォルダ以下にmodel.binという名前で配置するとコマンドラインオプションの指定無しで動かせます。ニューラルネットワークの構造と学習済みモデルファイルが一致しないとロードできないので、取得したモデルファイルのリリースバージョンとTamaGoのバージョンが一致しているかに注意してください。  
Version 0.12.0で追加された2つのモデルファイルについて、探索回数ごとのCGOSのBayes ELOは以下の通りです。
|   | ファイル名         | 1手あたりの探索回数 | Bayes ELO | 
|---|--------------------|---------------------|-----------|
| 1 | rl-model-64x6.bin  |                 100 |      2440 |
| 2 | rl-model-64x6.bin  |                1000 |      2600 |
| 3 | rl-model-128x6.bin |                 100 |      2510 |
| 4 | rl-model-128x6.bin |                1000 |      2800 |

それぞれの起動オプションは以下のとおりです。rl-model-128x6.binを利用する際には`nn/network/dual_net.py`に定義されている`filters`を64から128に変更してください。  
No.1
```bash
python3 main.py --visits 100 --komi 7.0 --superko true --cgos-mode true --noise true --model model/rl-model-64x6.bin
```
No.2
```bash
python3 main.py --visits 1000 --komi 7.0 --superko true --cgos-mode true --noise true --model model/rl-model-64x6.bin
```
No.3
```bash
python3 main.py --visits 100 --komi 7.0 --superko true --cgos-mode true --noise true --model model/rl-model-128x6.bin
```
No.4
```bash
python3 main.py --visits 1000 --komi 7.0 --superko true --cgos-mode true --noise true --model model/rl-model-128x6.bin
```

# How to execute supervised learning
教師あり学習の実行方法については[こちら](supervised_learning.md)をご参照ください。

# How to execute reinforcement learning
強化学習の実行方法については[こちら](reinforcement_learning.md)をご参照ください。

# GoGui analyze commands
[GoGui](https://sourceforge.net/projects/gogui/)を使用すると現局面のPolicyの値を表示したり、Policyの値の大きさに応じた色付けをできます。  
Policyの値は0.0〜1.0の範囲で表示されます。

![Policyの値の表示](../../img/gogui_analyze_policy.png)


Policyの値による色付けはPolicyの値が大きいほど赤く、小さいほど青く表示されます。

![Policyの値で色付け](../../img/gogui_analyze_policy_color.png)

# Analyze commands
TamaGoはバージョン0.7.0からlz-analyze, lz-genmove_analyzeをサポートしています。
SabakiやLizzieからご利用ください。

![解析コマンドの例](../../img/lz_analyze_sample.png)

# CGOS analyze mode
TamaGoはバージョン0.7.0からcgos-analyze, cgos-genmove_analyzeをサポートしています。[Computer Go Server (CGOS)](http://www.yss-aya.com/cgos/)に接続する際は、--cgos-modeオプションをTrueにすることで読み筋などの情報を表示することができます。

![CGOSでの動作例](../../img/cgos-analyze.png)

![CGOSでの読み筋表示](../../img/cgos-analyze-pv.png)

# GTP extension command
TamaGoはGTPの独自拡張としてtamago-readsgfコマンドをサポートします。これはGTP標準のloadsgfコマンドと似ていますが、SGFファイルのパスではなくSGF文字列そのものを引数として、次の例のように使います。loadsgfとは異なり`move_number`の指定はできません。また、SGF文字列は改行を含んではいけません。

```
tamago-readsgf (;SZ[9]KM[7];B[fe];W[de])
```

# Tree visualization
TamaGoはバージョン0.10.0から探索木の可視化機能をサポートしています。詳細については[こちら](tree_visualization.md)をご参照ください。

# License
ライセンスはApache License ver 2.0です。

# TamaGo
TamaGo is a Go (Weiqi, Baduk) engine implemented in Python.
TamaGo has following features,
 - Supervised learning using SGF-format files.
 - Reinforcement learning with Gumbel AlphaZero method.
 - Move generation using Monte-Carlo tree search and a trained neural network model.

TamaGo runs on Python 3.11 or higher. TamaGo has been confirmed to work with Python 3.11, 3.12, and 3.13.

日本語は[こちら](doc/ja/README.md)をご覧ください。

中文文檔請看[這裡](doc/cn/README.md)。

- [TamaGo](#tamago)
- [Requirements](#requirements)
- [Installation](#installation)
- [How to execute GTP engine](#how-to-execute-gtp-engine)
  - [Examples of TamaGo execution as GTP engine.](#examples-of-tamago-execution-as-gtp-engine)
  - [Trained neural network parameters file.](#trained-neural-network-parameters-file)
- [How to execute supervised learning](#how-to-execute-supervised-learning)
- [How to execute reinforcement learning](#how-to-execute-reinforcement-learning)
- [GoGui analyze commands](#gogui-analyze-commands)
- [Analyze commands](#analyze-commands)
- [CGOS analyze mode](#cgos-analyze-mode)
- [GTP extension command](#gtp-extension-command)
- [Tree visualization](#tree-visualization)
- [License](#license)

# Requirements
| Package | Minimum version | Purpose |
|---|---|---|
| `click` | 6.7 | Command-line options |
| `numpy` | 1.20.0 | Numerical computation |
| `torch` | 2.3.0 | Neural network training and inference |
| `graphviz` | 0.19.1 | Search tree visualization |
| `matplotlib` | 3.7.5 | Search tree visualization |

# Installation
Run the following command from the TamaGo directory with Python 3.11 or later.
```
python -m pip install -r requirements.txt
```
You can use TamaGo with CPU only. It is recommended that you set up your computer so that you can use a GPU when executing neural network learning.

# How to execute GTP engine
When using a GUI that supports GTP (Go Text Protocol), the following command canb be used TamaGo as a engine,
```
python main.py
```

TamaGo's command line options are as follows,

| Option | Description | Value | Example of value | Default value | Note |
| --- | --- | --- | --- | --- | --- |
| `--size` | Size of go board | Integer number more than 1 and less than or equal to BOARD_SIZE | 9  | BOARD_SIZE | BOARD_SIZE is defined in board/constant.py. |
| `--superko` | Activation super-ko rule | true or false | true | false | It supports only positional super-ko. |
| `--model` | Trained model | File path | model/sl-model.bin | model/model.bin | Relative paths are resolved from the TamaGo directory. |
| `--use-gpu` | Flag to use a GPU | true or false | true | false | |
| `--policy-move` | Flag to move according to Policy distribution | true or false | true | false | |
| `--sequential-halving` | Flag to use SHOT (Sequential Halving applied to trees) for searching | true or false | true | false | It's for debugging |
| `--visits` | The number of visits per move | Integer number more than 0 | 1000 | 1000 | When you use '--strict-visits', '--const-time' or '--time' options, this option is ignored. |
| `--strict-visits` | Same as `--visits`, but never stop early even if the best move is clear | Integer number more than 0 | 1000 | None | When you use '--const-time' or '--time' options, this option is ignored. |
| `--const-time` | Time to thinking per move | Real number more than 0 | 10.0 | None | Ignored when `--time` is specified. |
| `--time` | Total remaining time for a game | Real number more than 0 | 600.0 | None | |
| `--batch-size` | Mini-batch size for MCTS | Integer number more than 0 | 13 | NN_BATCH_SIZE | NN_BATCH_SIZE is defined in mcts/constant.py. |
| `--tree-size` | Maximum number of MCTS nodes | Integer number more than 0 | 100000 | MCTS_TREE_SIZE | MCTS_TREE_SIZE is defined in mcts/constant.py. |
| `--cgos-mode` | Enable to capture all dead stones. | true or false | true | false | |
| `--komi` | Komi in points | Real number | 7.5 | 7.0 | |
| `--noise` | Mix Dirichlet noise into the root policy | true or false | true | false | 75% policy and 25% noise. |
| `--animation-pv-wait` | Pause per variation (seconds) | Real number | 0.5 | -1.0 | Used with `lz-analyze`. |
| `--animation-move-wait` | Pause per move (seconds) | Real number | 0.1 | -1.0 | Used with `lz-analyze`. |

## Examples of TamaGo execution as GTP engine.
1) Run a 9×9 model on the CPU.
```
python main.py --size 9 --model model/model.bin --use-gpu false
```
2) Activating super-ko rule.
```
python main.py --superko true
```
3) Using model/sl-model.bin as a trained file, generating moves with Policy distribution.
```
python main.py --model model/sl-model.bin --policy-move true
```
4) Setting total remaining time to 10 minites.
```
python main.py --time 600
```
5) Setting the number of visits per move to 500.
```
python main.py --visits 500
```
6) Setting time to thinking time per move to 10 seconds.
```
python main.py --const-time 10.0
```
7) Settings for testing on CGOS.
```
python main.py --model model/sl-model.bin --use-gpu true --cgos-mode true --superko true --batch-size 13 --time 600 --komi 7 --tree-size 200000
```

8) Encourage more varied moves by adding Dirichlet noise at the root only.

```bash
python main.py --model model/model.bin --noise true --visits 1000
```

## Trained neural network parameters file.
Download a compatible model from [Releases](https://github.com/kobanium/TamaGo/releases). Save it as `model/model.bin` or specify its path with `--model`. The model must match the network architecture. Models from before v0.6.0 are incompatible.

Starting with v0.12.0, TamaGo infers the filter count, residual block count and board size from the DualNet weights. Switch between the 64- and 128-filter models with `--model`. Match `--size` to the model. Both models below use a 9×9 board.

The table shows CGOS Bayes Elo ratings for the two models introduced in TamaGo v0.12.0 at 100 and 1,000 visits per move.

| No. | Model file | Visits per move | Bayes Elo |
|---|---|---:|---:|
| 1 | `rl-model-64x6.bin` | 100 | 2440 |
| 2 | `rl-model-64x6.bin` | 1000 | 2600 |
| 3 | `rl-model-128x6.bin` | 100 | 2510 |
| 4 | `rl-model-128x6.bin` | 1000 | 2800 |

Save the model files in `model/`, then run the command matching the row number above.

**1. `rl-model-64x6.bin` at 100 visits per move**

```bash
python3 main.py --visits 100 --komi 7.0 --superko true --cgos-mode true --noise true --model model/rl-model-64x6.bin
```

**2. `rl-model-64x6.bin` at 1000 visits per move**

```bash
python3 main.py --visits 1000 --komi 7.0 --superko true --cgos-mode true --noise true --model model/rl-model-64x6.bin
```

**3. `rl-model-128x6.bin` at 100 visits per move**

```bash
python3 main.py --visits 100 --komi 7.0 --superko true --cgos-mode true --noise true --model model/rl-model-128x6.bin
```

**4. `rl-model-128x6.bin` at 1000 visits per move**

```bash
python3 main.py --visits 1000 --komi 7.0 --superko true --cgos-mode true --noise true --model model/rl-model-128x6.bin
```

For historical reference, the v0.6.3 supervised model (`sl-model.bin`) achieved a 92.0% win rate against GNU Go level 10 (about +420 Elo). At 100 visits per move, it achieved 73.8% against Ray v9.0 at 10,000 playouts per move (about +180 Elo).

# How to execute supervised learning
For more information on how to execute supervised learning, please check [here](doc/en/supervised_learning.md).

# How to execute reinforcement learning
For more information on how to execute reinforcement learning, please check [here](doc/en/reinforcement_learning.md).

# GoGui analyze commands
When you use [GoGui](https://sourceforge.net/projects/gogui/), you can check Policy values for current position, and color according to Policy values.  
Value range of Policy is more than or equal 0.0 and less than or equal to 1.0.

![Display policy value](img/gogui_analyze_policy.png)

Redder is higher value, bluer is lower value.

![Coloring policy value](img/gogui_analyze_policy_color.png)

# Analyze commands
TamaGo version 0.7.0 supports lz-analyze and lz-genmove_analyze commands. When you use Lizzie or Sabaki, you can analyze positions using these commands.
![lz-analyze-sample](img/lz_analyze_sample.png)

# CGOS analyze mode
TamaGo version 0.7.0 supports cgos-analyze, cgos-genmove_analyze commands. When you connect [Computer Go Server (CGOS)](http://www.yss-aya.com/cgos/) for testing TamaGo, you can check search information enabling --cgos-mode option.

![cgos-analyze](img/cgos-analyze.png)

![cgos-analyze-pv](img/cgos-analyze-pv.png)

# GTP extension command
TamaGo supports tamago-readsgf command as an original extension of GTP. Similar to the standard GTP command loadsgf, it accepts a literal SGF string instead of an SGF file path, as illustrated in the following example. However, unlike loadsgf, `move_number` is not supported. Additionally, the SGF string must not contain any newlines.

```
tamago-readsgf (;SZ[9]KM[7];B[fe];W[de])
```

# Tree visualization
TamaGo version 0.10.0 supports visualization of a search tree, please check [here](doc/en/tree_visualization.md).

# License
You can use TamaGo under [Apache License 2.0](LICENSE).

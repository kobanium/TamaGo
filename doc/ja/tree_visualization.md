# 探索木の可視化について
TamaGoは探索木の可視化機能をサポートしています。

実行例では、互換性のある `model/model.bin` とGraphvizの `dot` コマンドが必要です。`display` がない場合は、生成されたSVGをブラウザで開けます。

## 可視化機能の実行例
```
(echo 'tamago-readsgf (;SZ[9]KM[7];B[fe];W[de];B[ec])';
 echo 'lz-genmove_analyze 7777777';
 echo 'undo';
 echo 'tamago-dump_tree') \
| python3 main.py --model model/model.bin --strict-visits 100 \
| grep dump_version | gzip > tree.json.gz
python3 graph/plot_tree.py tree.json.gz tree_graph
display tree_graph.svg
```

![探索木の可視化結果](../../img/tree_graph.png)

## graph/plot_tree.pyのコマンドライン引数

| 引数 | 概要 | 設定する値 | 設定値の例 | 備考 |
|---|---|---|---|---|
| INPUT_JSON_PATH | `tamago-dump_tree` で出力した探索木 | JSONファイル（gzip圧縮可） | tree.json.gz | |
| OUTPUT_IMAGE_PATH | 出力先 | 拡張子を除いたパス | tree_graph | `.svg` が自動で付きます。 |

## graph/plot_tree.pyのオプション

| オプション | 概要 | 設定する値 | 設定値の例 | デフォルト値 | 備考 |
|---|---|---|---|---|---|
| `--around-pv` | 主分岐のまわりのみ表示するフラグ | true または false | true | false | |

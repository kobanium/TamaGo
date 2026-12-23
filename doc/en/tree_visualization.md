# About tree visualization
TamaGo can render a search tree as an SVG file.

The example requires a compatible `model/model.bin` and the Graphviz `dot` executable. You can open the SVG in a browser if `display` is unavailable.

## Example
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

![Result of search tree visualization](../../img/tree_graph.png)

## Command line arguments for graph/plot_tree.py

| Argument | Description | Value | Example of value | Note |
|---|---|---|---|---|
| INPUT_JSON_PATH | Search tree from `tamago-dump_tree` | JSON or gzip-compressed JSON | tree.json.gz | |
| OUTPUT_IMAGE_PATH | Output path | Path without extension | tree_graph | `.svg` is appended automatically. |

## Option for graph/plot_tree.py

| Option | Description | Value | Example of value | Default value | Note |
|---|---|---|---|---|---|
| `--around-pv` | Show only the principal variation and the immediate children of its nodes. | true or false | true | false | |

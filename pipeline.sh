#!/bin/sh
set -eu
cd "$(dirname "$0")"

rounds=${ROUNDS:-100}
use_gpu=${USE_GPU:-true}
use_gnugo=${USE_GNUGO:-auto}

case "$rounds" in
    0*|*[!0-9]*) echo "ROUNDS must be a positive integer without leading zeros." >&2; exit 2 ;;
esac
case "$use_gpu" in
    true|false) ;;
    *) echo "USE_GPU must be true or false." >&2; exit 2 ;;
esac
case "$use_gnugo" in
    auto|true|false) ;;
    *) echo "USE_GNUGO must be auto, true or false." >&2; exit 2 ;;
esac
if [ "$use_gnugo" != false ] && ! command -v gnugo >/dev/null 2>&1; then
    if [ "$use_gnugo" = true ]; then
        echo "GNU Go is required but gnugo was not found." >&2
        exit 1
    fi
    echo "GNU Go not found. Using self-play results without rescoring." >&2
    use_gnugo=false
fi

round=1
while [ "$round" -le "$rounds" ]; do
    echo "Round $round/$rounds"
    python3 selfplay_main.py --save-dir archive --model model/rl-model.bin --use-gpu "$use_gpu"
    if [ "$use_gnugo" != false ]; then
        python3 get_final_status.py
    fi
    python3 train.py --rl true --kifu-dir archive --use-gpu "$use_gpu"
    round=$((round + 1))
done

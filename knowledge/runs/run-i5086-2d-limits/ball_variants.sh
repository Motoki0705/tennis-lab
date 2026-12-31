#!/usr/bin/env bash
# 解像度とコマ間隔を変えた球の予測。10 コマごとに採点する（窓の中のコマは連続のまま）。
set -euo pipefail
data=$1 external=$2 output=$3
run() {  # 入力の高さ、WASB/TrackNetV2 の窓数、TOTNet の窓数、残りは追加の引数
  local height=$1 batch=$2 totnet=$3; shift 3
  local common=(--source meiji --data "$data" --external "$external" --output "$output" --input-height "$height" --every 10)
  .venv/bin/python knowledge/runs/run-i5086-2d-limits/predict_ball.py "${common[@]}" --models tracknetv2 wasb --batch "$batch" "$@"
  .venv/bin/python knowledge/runs/run-i5086-2d-limits/predict_ball.py "${common[@]}" --models totnet --half --totnet-batch "$totnet" "$@"
}
run 288 8 4                                              # 基準（軌跡による絞り込みなし）
run 288 8 4 --stride 2                                   # 学習映像と同じ約30 fps の間隔
for source in 144 216 360 1080; do run 288 8 4 --source-height "$source"; done
run 432 2 2
run 576 1 1
run 720 1 1

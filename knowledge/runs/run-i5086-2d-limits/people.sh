#!/usr/bin/env bash
# 選手検出の推論。引数: 映像のデータセット、重みのある repo、出力の親（external/ と dino_extension/ を含む）、出力名、モデル、残りは追加の引数
set -euo pipefail
data=$1 root=$2 base=$(cd "$3" && pwd) name=$4 models=$5; shift 5
export PYTHONPATH="$PWD:$base/external/rfdetr_site"
export TENNIS_LAB_DINO_EXTENSION="$base/dino_extension/lib/MultiScaleDeformableAttention.so"
for model in $models; do
  .venv/bin/python knowledge/runs/run-i5086-2d-limits/predict_people.py --data "$data" --root "$root" --model "$model" --output "$base/$name" "$@"
done

#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
out=${1:?pass the new output directory}
main_checkout=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
module=src.tennis_scene.evaluation.body_placement
benchmark="$main_checkout/data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6"
models="$main_checkout/ckpt/body_models"
test "$(git rev-parse HEAD)" = 0bc1cec7d843ad0b8a50dd12adebf127dd4b0989
test -z "$(git status --porcelain=v1 --ignore-submodules=none)"
sha256sum "$benchmark/manifest.json" knowledge/runs/run-i2743-player-motion-d0/evaluation-manifest.json > "$out/input-sha256.txt"
set -x
/usr/bin/time -f 'wall_s=%e user_s=%U system_s=%S max_rss_kib=%M' -o "$out/reference.time"   .venv/bin/python -m "$module" reference --split val --benchmark "$benchmark" --output "$out/reference"
/usr/bin/time -f 'wall_s=%e user_s=%U system_s=%S max_rss_kib=%M' -o "$out/baseline.time"   .venv/bin/python -m "$module" replay --split val --benchmark "$benchmark" --body-models "$models" --output "$out/baseline"
sha256sum "$out/reference/receipt.json" "$out/baseline/receipt.json" > "$out/baseline-sha256.txt"

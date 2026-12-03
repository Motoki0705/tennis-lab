#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
out=${1:?pass the output directory}
candidate_commit=${2:?pass the full candidate commit}
eval_tree="${3:?pass the evaluation checkout}"
main_checkout=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
benchmark="$main_checkout/data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6"
models="$main_checkout/ckpt/body_models"
module=src.tennis_scene.evaluation.body_placement
test "$(git rev-parse HEAD)" = "$candidate_commit"
test -z "$(git status --porcelain=v1 --untracked-files=all --ignore-submodules=none)"
test -f "$out/baseline/receipt.json"
test -f "$out/reference/receipt.json"
set -x
/usr/bin/time -f 'wall_s=%e user_s=%U system_s=%S max_rss_kib=%M' -o "$out/candidate.time"   .venv/bin/python -m "$module" replay --split val --benchmark "$benchmark" --body-models "$models"   --placement-overrides "$out/overrides.json" --output "$out/candidate"
cd "$eval_tree"
test "$(git rev-parse HEAD)" = 9bdf7f649946b5942475cb6eb52db7cb39ac7c28
test -z "$(git status --porcelain=v1 --untracked-files=all --ignore-submodules=none)"
/usr/bin/time -f 'wall_s=%e user_s=%U system_s=%S max_rss_kib=%M' -o "$out/score.time"   .venv/bin/python -m "$module" score --split val --benchmark "$benchmark" --reference "$out/reference"   --baseline "$out/baseline" --candidate "$out/candidate" --output "$out/report.json"
sha256sum "$out/overrides.json" "$out/candidate/receipt.json" "$out/report.json" > "$out/candidate-sha256.txt"

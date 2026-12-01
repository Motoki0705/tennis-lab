#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
repo=${TENNIS_REPO:?Set TENNIS_REPO to the implementation checkout}
s3=${S3_EXPORT:?Set S3_EXPORT to the pinned C3 oracle scope.json}
pilot=${PILOT_RELEASE:?Set PILOT_RELEASE to the retained C6 pilot release}
output=${OUT:?Set OUT to a new JSON file under the implementation outputs directory}
cd -- "$repo"
test "$(git rev-parse HEAD)" = "$(jq -er '.implementation_head' "$SCRIPT_DIR/pilot-train-val.json")"
test -z "$(git status --porcelain -- src)"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
meiji=data/tennis_multiview/processed/meiji_4cam
.venv/bin/python -B "$SCRIPT_DIR/evaluate.py" \
  --v5 "$meiji/benchmarks/multiview-v5" \
  --s3-export "$s3" --terminal-gt "$meiji/point_outcome_gt/terminal_cause_gt.v1.json" \
  --serve-observations "$meiji/point_outcome_gt/observations_v1/serves.tsv" \
  --pilot-release "$pilot" --output "$output"

actual=$(jq -Sc 'del(.wall_seconds) | .conditions |= map_values(del(.per_clip))' "$output")
expected=$(jq -Sc '.' "$SCRIPT_DIR/pilot-train-val.json")
test "$actual" = "$expected"
echo 'The frozen train/val pilot summary matches'

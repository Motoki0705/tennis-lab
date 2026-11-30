#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=${TENNIS_REPO:?Set TENNIS_REPO to the implementation checkout}
pilot=${PILOT:?Set PILOT to the retained Stage A pilot output}
c3_export=${C3_DB_EXPORT:?Set C3_DB_EXPORT to the saved C3 oracle Auto export}
checkpoint=${REFINER_CKPT:?Set REFINER_CKPT to the checkpoint recorded in issue 2542}
out=${OUT:?Set OUT to a new versioned repro directory}
cd -- "$repo"
expected_head=f75f15ca5393bce2036460e1d4492cc4b7f1ca04
if [[ "$(git rev-parse HEAD)" != "$expected_head" ]]; then
  git diff --quiet 76febf44e33300b00e360118100b84fbe26e7da9 HEAD -- src uv.lock || {
    echo 'Use the recorded implementation or the source tree merged by PR #2997' >&2
    exit 2
  }
fi
test -z "$(git status --porcelain -- src uv.lock)"
mkdir -- "$out"

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
v5=data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5
reference=knowledge/runs/run-i2937-b2-ball-first-pilot/reference.json
gt=data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v1.json
.venv/bin/python -B "$SCRIPT_DIR/clock_audit.py" --pilot "$pilot" --v5 "$v5" \
  --reference "$reference" --output "$out/clock-audit.json"
OMP_NUM_THREADS=4 .venv/bin/python -B "$SCRIPT_DIR/refine_windows.py" \
  --release "$pilot/reconstruction/releases/auto-windows-pilot-v1" \
  --checkpoint "$checkpoint" --output "$out/refiner"
.venv/bin/python -B "$SCRIPT_DIR/compare_inputs.py" --pilot "$pilot" --v5 "$v5" \
  --reference "$reference" --c3-report knowledge/runs/run-i2937-auto-point-rule-stream \
  --c3-db-export "$c3_export" --terminal-gt "$gt" \
  --scorer "$SCRIPT_DIR/../run-i2961-unsegmented-auto-pilot/evaluate.py" \
  --refined "$out/refiner" --output "$out/paired-evaluation.json"

compare_json() {
  local expected actual
  expected=$(jq -Sc "$1" "$2")
  actual=$(jq -Sc "$1" "$3")
  test "$expected" = "$actual"
}
compare_json 'del(.wall_seconds)' "$SCRIPT_DIR/clock-audit.json" "$out/clock-audit.json"
compare_json 'del(.wall_seconds, .clips[].seconds)' "$SCRIPT_DIR/refiner-receipt.json" "$out/refiner/receipt.json"
compare_json 'del(.wall_seconds_before_diagnosis)' "$SCRIPT_DIR/paired-evaluation.json" "$out/paired-evaluation.json"
echo 'Clock audit, refiner predictions and paired point evaluation verified'

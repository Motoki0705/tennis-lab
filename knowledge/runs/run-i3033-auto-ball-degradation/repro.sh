#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
repo=${TENNIS_REPO:?Set TENNIS_REPO to the implementation checkout}
baseline=${BASELINE_TRACK:?Set BASELINE_TRACK to the C7 baseline.npz}
score_020=${SCORE_020_TRACK:?Set SCORE_020_TRACK to the C7 score-020.npz}
pair_temporal=${PAIR_020_TEMPORAL_TRACK:?Set PAIR_020_TEMPORAL_TRACK to the C10 pair-020-temporal.npz}
c9=${C9_EVIDENCE:?Set C9_EVIDENCE to the C9 output directory with frames/}
s3=${S3_EXPORT:?Set S3_EXPORT to the C3 oracle scope.json}
output=${OUT:?Set OUT to a new versioned directory under outputs}
cd -- "$repo"
meiji=data/tennis_multiview/processed/meiji_4cam
export PYTHONPATH="$PWD:$PWD/knowledge/runs/run-i2992-auto-ball-coverage${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -B "$SCRIPT_DIR/evaluate_degradation.py" \
  --v5 "$meiji/benchmarks/multiview-v5" \
  --timeline knowledge/runs/run-i2937-b2-ball-first-pilot/reference.json \
  --terminal-gt "$meiji/point_outcome_gt/terminal_cause_gt.v1.json" \
  --serve-observations "$meiji/point_outcome_gt/observations_v1/serves.tsv" \
  --settings knowledge/runs/run-i2937-auto-point-rule-stream/match-settings.json \
  --s3-export "$s3" --baseline-track "$baseline" --score-020-track "$score_020" \
  --pair-020-temporal-track "$pair_temporal" --c9-evidence "$c9" --output "$output" "$@"
exec .venv/bin/python -B "$SCRIPT_DIR/export_results.py" "$output"

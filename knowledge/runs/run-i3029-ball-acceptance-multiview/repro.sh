#!/usr/bin/env bash
set -euo pipefail

run_dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo=${TENNIS_REPO:?Set TENNIS_REPO to the implementation checkout}
detector=${DETECTOR_RUN:?Set DETECTOR_RUN to the C7 full-length detector run}
alignment=${ALIGNMENT:?Set ALIGNMENT to the pinned aligned camera descriptor}
baseline=${BASELINE_TRACK:?Set BASELINE_TRACK to the C7 baseline.npz}
score_020=${SCORE_020_TRACK:?Set SCORE_020_TRACK to the C7 score-020.npz}
c9=${C9_EVIDENCE:?Set C9_EVIDENCE to the C9 output directory with frames/}
s3=${S3_EXPORT:?Set S3_EXPORT to the C3 oracle scope.json}
output=${OUT:?Set OUT to a new versioned directory under outputs}
cd -- "$repo"
export PYTHONPATH="$PWD:$PWD/knowledge/runs/run-i2992-auto-ball-coverage:$PWD/knowledge/runs/run-i3021-ball3d-stage-diagnosis${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec .venv/bin/python -B "$run_dir/compare.py" \
  --detector-run "$detector" --alignment "$alignment" \
  --i935-checkpoint ckpt/ball_detection/i935-mixed-ft-s42-epoch09.ckpt \
  --baseline-track "$baseline" --score-020-track "$score_020" \
  --s3-export "$s3" --c9-evidence "$c9" --output "$output" "$@"

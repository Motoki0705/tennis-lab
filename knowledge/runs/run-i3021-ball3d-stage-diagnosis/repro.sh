#!/usr/bin/env bash
set -euo pipefail

run_dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo=${TENNIS_REPO:?Set TENNIS_REPO to the implementation checkout}
detector=${DETECTOR_RUN:?Set DETECTOR_RUN to the C7 full-length detector run}
alignment=${ALIGNMENT:?Set ALIGNMENT to the pinned camera descriptor}
refiner=${REFINER_CHECKPOINT:?Set REFINER_CHECKPOINT to the pinned Refiner weights}
baseline=${BASELINE_TRACK:?Set BASELINE_TRACK to the C7 baseline.npz}
s3=${S3_EXPORT:?Set S3_EXPORT to the C3 oracle scope.json}
output=${OUT:?Set OUT to a new versioned directory under outputs}
cd -- "$repo"

export PYTHONPATH="$PWD:$PWD/knowledge/runs/run-i2992-auto-ball-coverage${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec .venv/bin/python -B "$run_dir/diagnose.py" \
  --detector-run "$detector" --alignment "$alignment" --refiner "$refiner" \
  --i935-checkpoint ckpt/ball_detection/i935-mixed-ft-s42-epoch09.ckpt \
  --baseline-track "$baseline" --s3-export "$s3" --output "$output" "$@"

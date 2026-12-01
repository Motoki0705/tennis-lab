#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
repo=${TENNIS_REPO:?Set TENNIS_REPO to the implementation checkout}
source_run=${DETECTOR_RUN:?Set DETECTOR_RUN to the verified full-length detector run}
alignment=${ALIGNMENT:?Set ALIGNMENT to the pinned aligned_cameras descriptor}
refiner=${REFINER_CHECKPOINT:?Set REFINER_CHECKPOINT to the pinned CPU Refiner weights}
s3=${S3_EXPORT:?Set S3_EXPORT to the pinned C3 oracle scope.json}
output=${OUT:?Set OUT to a new versioned directory under outputs}
cd -- "$repo"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec .venv/bin/python -B "$SCRIPT_DIR/sweep.py" \
  --source "$source_run" --alignment "$alignment" --refiner "$refiner" \
  --s3-export "$s3" --output "$output" "$@"

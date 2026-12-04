#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
cd "$repo"

export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH=.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

run_dir="${1:?Pass the existing GPU output directory}"
.venv/bin/python -B "$SCRIPT_DIR/verify-triangulation.py" "$run_dir"
.venv/bin/python -B "$SCRIPT_DIR/analyze-spans.py" "$run_dir"
.venv/bin/python -B "$SCRIPT_DIR/compare-artifacts.py" "$run_dir"

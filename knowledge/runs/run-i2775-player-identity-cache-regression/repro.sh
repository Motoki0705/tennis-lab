#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" != 2 ]]; then
  printf '%s\n' 'usage: bash knowledge/runs/run-i2775-player-identity-cache-regression/repro.sh CACHE_DIR OUTPUT_DIR' >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=
export OPENBLAS_NUM_THREADS=1
exec .venv/bin/python "$SCRIPT_DIR/regression.py" --cache "$1" --output "$2"

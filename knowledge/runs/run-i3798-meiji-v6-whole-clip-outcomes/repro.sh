#!/usr/bin/env bash
# Run from the implementation checkout.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${C16_PLAYER:?Set the path to the pinned match_default observations}"
: "${OUT:=outputs/issue-3798-repro}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PGOPTIONS='-c default_transaction_read_only=on'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=''
.venv/bin/python "$SCRIPT_DIR/run_v6.py" reviewed_sequence --players "$C16_PLAYER" --output "$OUT"
.venv/bin/python "$SCRIPT_DIR/run_v6.py" auto --output "$OUT"
.venv/bin/python "$SCRIPT_DIR/pack.py" "$OUT"

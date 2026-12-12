#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(realpath -- "${1:?Pass the clean checkout}")
run_dir=$(realpath -- "${2:?Pass the prepared clip_027 input directory}")
receipt=$(realpath -- "${3:?Pass a new path for the parity receipt}")
shift 3
cd -- "$repo"
test "$(git rev-parse HEAD)" = d2288989d2cc404d028ae28a04c7f2cdab6f356a
test ! -e "$receipt"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MAX_JOBS=2
bash .spin/bootstrap.sh --profile scene --no-hooks "$@"
exec .venv/bin/python -B "$SCRIPT_DIR/compare-people-engines.py" "$run_dir" "$receipt"

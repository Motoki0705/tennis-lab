#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(git rev-parse --show-toplevel)
scene=$(realpath "${1:?Path to the pinned clip_027 scene directory}")
receipt=$(realpath --canonicalize-missing -- "${2:?Path for a new metrics JSON}")
python=${3:-.venv/bin/python}
cd "$repo"

head=28aa4568a41f8b5f3d9f950902a829cfdc41c33a
git diff --exit-code "$head" HEAD -- src .spin/bootstrap.sh pyproject.toml uv.lock
git diff --exit-code HEAD -- src .spin/bootstrap.sh pyproject.toml uv.lock
export PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec "$python" -B "$SCRIPT_DIR/compare-installed-engines.py" "$scene" "$SCRIPT_DIR/clip-inputs.json" "$receipt" "${@:4}"

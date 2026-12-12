#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
scene=$(realpath -- "${1:?Path to the pinned clip_027 scene directory}")
receipt=$(realpath --canonicalize-missing -- "${2:?Path for a new metrics JSON}")
python=${3:-.venv/bin/python}
cd "$(git rev-parse --show-toplevel)"
test ! -e "$receipt"
export PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$python" -B -m src.tennis_scene.scripts.tensorrt prepare
exec "$python" -B "$SCRIPT_DIR/verify-profile.py" "$scene" "$receipt"

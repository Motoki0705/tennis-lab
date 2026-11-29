#!/usr/bin/env bash
# Run from the repository root. Use a new output directory for an independent run.
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
out=${1:?Pass a new output directory under outputs/}
.venv/bin/python "$SCRIPT_DIR/diagnose.py" --output "$out"
.venv/bin/python "$SCRIPT_DIR/check_diagnostic.py" --result "$out"
.venv/bin/python "$SCRIPT_DIR/body_geometry_check.py" --clip video_000/clip_024 --output "$out/body-geometry.json"
.venv/bin/python "$SCRIPT_DIR/review_frames.py" --diagnosis "$out" --output "$out/review"

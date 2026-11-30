#!/usr/bin/env bash
# Run from the repository root with the existing D0 episodes and a new output directory.
set -euo pipefail
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=. MPLBACKEND=Agg
run=knowledge/runs/run-i2743-player-motion-d0
diagnosis=${1:?Pass the D0 output directory}
out=${2:?Pass a new output directory under outputs/}
.venv/bin/python "$run/audit_display.py" --diagnosis "$diagnosis" --output "$out/audit.json"
bash "$run/export_display.sh" "$out/blender"
.venv/bin/python "$run/display_examples.py" --blender "$out/blender" --audit "$out/audit.json" --output "$out/frames"

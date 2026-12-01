#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export HF_HUB_DISABLE_PROGRESS_BARS=1

output_dir=${EVENT_VLM_OUTPUT_DIR:-outputs/event_vlm/input_probe}
export HF_MODULES_CACHE=${HF_MODULES_CACHE:-"$output_dir/modules"}
hub=${TENNIS_VLM_HUB_CACHE:-"$output_dir/hub"}

.venv/bin/python "$SCRIPT_DIR/measure_windows.py" --hub "$hub" --output "$output_dir/measurements.json" "$@" </dev/null

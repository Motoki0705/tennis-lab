#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${LSB_JOBID:?}" "${TENNIS_MEIJI_IA_OUTPUT_DIR:?}" "${TENNIS_MEIJI_IA_DRIVE_OUTPUTS:?}"
[[ ${LSB_QUEUE:-} == gpu && $# == 3 && $2 =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || exit 2
root=${TENNIS_MEIJI_IA_ROOT:?}
base="/hpc_share/$USER"
# Read only. No use of #4759's checkout, adapters, Python environment or output directories.
m5="$base/m5-4759"
cache="$base/eval-3388/cache/hf"
[[ -d "$m5/m5-overlay/transformers" && -d "$m5/linear-kernel" && -d "$cache" ]]
export PYTHONDONTWRITEBYTECODE=1 USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TIKTOKEN_CACHE_DIR="$root/cache/tiktoken-4891"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD:$m5/m5-overlay:$m5/linear-kernel${PYTHONPATH:+:$PYTHONPATH}"
destination=$("$root/venv/bin/python" -m src.tasks.mono_scene_fm.features.paths "$2")
exec "$root/venv/bin/python" -u -m src.tasks.mono_scene_fm.features.extract "$1" \
    --data "$base/data/4891-match001-v1" --cache "$cache" --chunk "$3" \
    --destination "$destination"

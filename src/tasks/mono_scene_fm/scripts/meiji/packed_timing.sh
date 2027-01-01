#!/usr/bin/env bash
# #5089: real updates from the BF16 grids and from the codes that packed_grids.sh has made,
# in turns. GPU queue, and no other job that reads the grids beside it.
#   packed_timing.sh [--trial]    See waiting/real.py.
set -euo pipefail
umask 077
: "${LSB_JOBID:?}" "${TENNIS_MEIJI_IA_OUTPUT_DIR:?}"
[[ ${LSB_QUEUE:-} == gpu ]] || exit 2
root=${TENNIS_MEIJI_IA_ROOT:?}
drawing="$root/cache/nvdiffrast-0.4.0"
(cd "$drawing" && sha256sum --quiet -c installed.sha256)
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$drawing${PYTHONPATH:+:$PYTHONPATH}"
exec "$root/venv/bin/python" -u -m src.tasks.mono_scene_fm.waiting.real "$@"

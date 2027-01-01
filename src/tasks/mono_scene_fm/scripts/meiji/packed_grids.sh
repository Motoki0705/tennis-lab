#!/usr/bin/env bash
# E037: the 1,280 training grids as codes, 249 GB straight to /hpc_share. CPU queue, and
# no other job that reads the grids beside it. Goes on where an earlier run ended.
#   packed_grids.sh Q1|Q2 WORKERS
set -euo pipefail
umask 077
: "${LSB_JOBID:?}" "${TENNIS_MEIJI_IA_OUTPUT_DIR:?}"
[[ ${LSB_QUEUE:-} == cpu && $# == 2 && $1 =~ ^Q[12]$ && $2 =~ ^[1-9][0-9]?$ ]] || exit 2
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "${TENNIS_MEIJI_IA_ROOT:?}/venv/bin/python" -u -m src.tasks.mono_scene_fm.selfcorrect.packed \
    "$1" --allmatch "/hpc_share/$USER/data/mono_scene_fm/allmatch-v1" --workers "$2"

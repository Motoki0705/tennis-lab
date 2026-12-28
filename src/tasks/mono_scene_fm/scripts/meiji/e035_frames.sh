#!/usr/bin/env bash
# E035: the 768 x 448 frames of all 795 views, lossless, straight to /hpc_share (57 GB).
# CPU queue. Goes on where an earlier run of the same commit or environment ended.
#   e035_frames.sh PROCESSES
set -euo pipefail
umask 077
: "${LSB_JOBID:?}"
[[ ${LSB_QUEUE:-} == cpu && $# == 1 && $1 =~ ^[1-9][0-9]?$ ]] || exit 2
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FFMPEG_THREADS=1
exec "${TENNIS_MEIJI_IA_ROOT:?}/venv/bin/python" -u -m src.tasks.mono_scene_fm.redraw.film \
    --allmatch "/hpc_share/$USER/data/mono_scene_fm/allmatch-v1" --processes "$1"

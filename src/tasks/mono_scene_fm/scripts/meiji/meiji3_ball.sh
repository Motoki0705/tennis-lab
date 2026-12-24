#!/usr/bin/env bash
# E028: i935 on whole frames, then a1024 crops, on the lens-free Meiji videos.
set -euo pipefail
umask 077
: "${LSB_JOBID:?}" "${TENNIS_MEIJI_IA_DRIVE_OUTPUTS:?}"
[[ ${LSB_QUEUE:-} == gpu && $# == 2 && $1 =~ ^ball(-trial)?$ ]] || exit 2
root=${TENNIS_MEIJI_IA_ROOT:?}
data="/hpc_share/$USER/data/mono_scene_fm/meiji3"
args=()
if [[ $1 == ball-trial ]]; then args+=(--trial); fi
if [[ -n $2 ]]; then
    [[ $2 =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}$ ]] || exit 2
    args+=(--prior-output "$root/runs/$2/result-files")
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FFMPEG_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
exec "$root/venv/bin/python" -u -m src.tasks.mono_scene_fm.multiview.ball2d detect \
    --inputs "$data/inputs" --videos "$data/videos" \
    --checkpoint "$root/e020/i935-mixed-ft-s42-epoch09.ckpt" \
    --output "${TENNIS_MEIJI_IA_OUTPUT_DIR:?}" "${args[@]}"

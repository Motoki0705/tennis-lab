#!/usr/bin/env bash
# One exclusive LSF attempt. Resume only from the named attempt's result files.
set -euo pipefail
umask 077
: "${LSB_JOBID:?}" "${TENNIS_MEIJI_IA_DRIVE_OUTPUTS:?}"
[[ ${LSB_QUEUE:-} == gpu && $# == 2 ]] || exit 2
root=${TENNIS_MEIJI_IA_ROOT:?}
out=${TENNIS_MEIJI_IA_OUTPUT_DIR:?}
data="/hpc_share/$USER/data/4891-match001-v1"
assets="$root/e020"
case "$1" in
    val) args=(--split val) ;;
    a512|a768|a1024|b1024) args=(--split train --methods "$1") ;;
    *) exit 2 ;;
esac
if [[ -n $2 ]]; then
    [[ $2 =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}$ ]] || exit 2
    args+=(--prior-output "$root/runs/$2/result-files")
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FFMPEG_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
exec "$root/venv/bin/python" -u -m src.tasks.mono_scene_fm.ball.hires_run \
    --data "$data" --seed "$assets/seed.npz" --output "$out" \
    --checkpoint "$assets/i935-mixed-ft-s42-epoch09.ckpt" "${args[@]}"

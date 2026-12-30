#!/usr/bin/env bash
# E028: people of the lens-free Meiji videos, in PyTorch with the weights of match_001.
# people-trial: three clips and one clip of match_001. bodies: HMR2 and GVHMR.
# fills: skeletons in the boxes of fill_boxes.
set -euo pipefail
umask 077
: "${LSB_JOBID:?}" "${TENNIS_LAB_DINO_EXTENSION:?}"
[[ ${LSB_QUEUE:-} == gpu && $# == 2 && $1 =~ ^(people(-trial)?|bodies|fills)$ ]] || exit 2
root=${TENNIS_MEIJI_IA_ROOT:?}
out=${TENNIS_MEIJI_IA_OUTPUT_DIR:?}
shared="/hpc_share/$USER"
data="$shared/data/mono_scene_fm/meiji3"
if [[ -n $2 ]]; then
    # Completed clips are reused when the code and settings are the same.
    [[ $1 == people* && $2 =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}$ ]] || exit 2
    cp -r "$root/runs/$2/result-files/observations" "$out/observations"
fi
# The job has one slot. Set every thread count here and in people.THREADS, because
# the automatic ones follow the allotted cores: 4 decode, 4 resize and prepare.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FFMPEG_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
ckpt="$shared/ckpt"
source "$(dirname "${BASH_SOURCE[0]}")/stages.sh"
videos=(--videos "$data/videos" --videos-sha256 "$(sha256sum < "$data/videos/manifest.json" | cut -d' ' -f1)")
case "$1" in
    people-trial)
        stage people observe --output "$out/match" --match "$shared/data/4891-match001-v1"
        stage people observe --output "$out/observations" "${videos[@]}" --trial
        ;;
    people) stage people observe --output "$out/observations" "${videos[@]}" ;;
    bodies) stage people recover --players "$data/players" "${videos[@]}" --output "$out/bodies" ;;
    fills) stage fill_poses --boxes "$data/fill-boxes" "${videos[@]}" --output "$out/drawn" ;;
esac

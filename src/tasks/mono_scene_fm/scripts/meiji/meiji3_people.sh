#!/usr/bin/env bash
# E028: people of the lens-free Meiji videos, in PyTorch with the weights of match_001.
# people-trial: three clips and one clip of match_001. bodies: HMR2 and GVHMR.
set -euo pipefail
umask 077
: "${LSB_JOBID:?}" "${TENNIS_LAB_DINO_EXTENSION:?}"
[[ ${LSB_QUEUE:-} == gpu && $# == 2 && $1 =~ ^(people(-trial)?|bodies)$ ]] || exit 2
root=${TENNIS_MEIJI_IA_ROOT:?}
out=${TENNIS_MEIJI_IA_OUTPUT_DIR:?}
shared="/hpc_share/$USER"
data="$shared/data/mono_scene_fm/meiji3"
if [[ -n $2 ]]; then
    # Completed clips are reused when the code and settings are the same.
    [[ $1 != bodies && $2 =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}$ ]] || exit 2
    cp -r "$root/runs/$2/result-files/observations" "$out/observations"
fi
# The job has one slot. Set every thread count here and in people.THREADS, because
# the automatic ones follow the allotted cores: 4 decode, 4 resize and prepare.
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FFMPEG_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
people() {
    local start=$SECONDS
    "$root/venv/bin/python" -u -m src.tasks.mono_scene_fm.multiview.people "$@" \
        --external "$root/checkout/third_party" --checkpoints "$shared/ckpt"
    echo "[meiji3] $1 ${*: -1}: $((SECONDS - start)) s"
}
videos=(--videos "$data/videos" --videos-sha256 "$(sha256sum < "$data/videos/manifest.json" | cut -d' ' -f1)")
case "$1" in
    people-trial)
        people observe --output "$out/match" --match "$shared/data/4891-match001-v1"
        people observe --output "$out/observations" "${videos[@]}" --trial
        ;;
    people) people observe --output "$out/observations" "${videos[@]}" ;;
    bodies) people recover --output "$out/bodies" --players "$data/players" "${videos[@]}" ;;
esac

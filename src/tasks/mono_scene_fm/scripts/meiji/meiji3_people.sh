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
stage() {
    local start=$SECONDS
    "$root/venv/bin/python" -u -m "src.tasks.mono_scene_fm.multiview.$1" "${@:2}" \
        --external "$root/checkout/third_party" --checkpoints "$shared/ckpt"
    echo "[meiji3] $1 $2 ${*: -1}: $((SECONDS - start)) s"
}
through_local_disk() {
    # NAME STAGE ARGS... The shared disk (NFS) has no rename that refuses to replace, so
    # the stage is published on the local disk and copied. A failure keeps the local result.
    local scratch name=$1
    shift
    mkdir -p "/var/tmp/$USER"
    scratch=$(mktemp -d "/var/tmp/$USER/meiji3-$name.XXXXXX")
    trap 'echo "[meiji3] kept on $(hostname): '"$scratch"'" >&2' EXIT
    stage "$@" --output "$scratch/$name" "${videos[@]}"
    [[ ! -e $out/$name && ! -e $out/$name.partial ]]
    cp -r "$scratch/$name" "$out/$name.partial"
    (cd "$scratch/$name" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$scratch/SHA256SUMS"
    (cd "$out/$name.partial" && sha256sum --quiet --strict -c "$scratch/SHA256SUMS")
    [[ $(find "$out/$name.partial" -type f | wc -l) == $(wc -l < "$scratch/SHA256SUMS") ]]
    # The directory gets its final name only after every file agreed.
    mv -T "$out/$name.partial" "$out/$name"
    trap - EXIT
    echo "[meiji3] $name: $(wc -l < "$scratch/SHA256SUMS") files copied and verified"
    rm -r "$scratch"
}
videos=(--videos "$data/videos" --videos-sha256 "$(sha256sum < "$data/videos/manifest.json" | cut -d' ' -f1)")
case "$1" in
    people-trial)
        stage people observe --output "$out/match" --match "$shared/data/4891-match001-v1"
        stage people observe --output "$out/observations" "${videos[@]}" --trial
        ;;
    people) stage people observe --output "$out/observations" "${videos[@]}" ;;
    bodies) through_local_disk bodies people recover --players "$data/players" ;;
    fills) through_local_disk drawn fill_poses --boxes "$data/fill-boxes" ;;
esac

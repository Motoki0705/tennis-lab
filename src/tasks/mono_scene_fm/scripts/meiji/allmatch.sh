#!/usr/bin/env bash
# The ball and the people of the clips that had no single-view inputs yet.
#   allmatch.sh ball PART PRIOR           i935 on whole frames, then a1024 crops
#   allmatch.sh people PART PRIOR         DINO, ViTPose-H and the appearance, as for 001
#   allmatch.sh people-trial CLIP ''      one clip, then its cost and a projection
# PART is a match, or a share such as match_003-2of4. PRIOR is an earlier run of the same
# part, or ''. Its finished views (ball) or components (people) are not computed again.
set -euo pipefail
umask 077
: "${LSB_JOBID:?}" "${TENNIS_MEIJI_IA_DRIVE_OUTPUTS:?}"
[[ ${LSB_QUEUE:-} == gpu && $# == 3 ]] || exit 2
root=${TENNIS_MEIJI_IA_ROOT:?}
out=${TENNIS_MEIJI_IA_OUTPUT_DIR:?}
shared="/hpc_share/$USER"
data="$shared/data/mono_scene_fm/allmatch-v1"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
[[ -z $3 || ( $1 != people-trial && $3 =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}$ ) ]] || exit 2
prior="$root/runs/$3/result-files"
case "$1" in
    ball)
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FFMPEG_THREADS=1
        args=()
        if [[ -n $3 ]]; then args+=(--prior-output "$prior"); fi
        # The checkpoint stays where E020 put it. Its SHA-256 is checked.
        exec "$root/venv/bin/python" -u -m src.tasks.mono_scene_fm.multiview.ball2d detect \
            --inputs "$data/inputs" --videos "$data/videos" --part "$2" \
            --checkpoint "$shared/qwen4-4891/e020/i935-mixed-ft-s42-epoch09.ckpt" \
            --output "$out" "${args[@]}"
        ;;
    people | people-trial)
        : "${TENNIS_LAB_DINO_EXTENSION:?}"
        # The job has one slot. The counts are those of meiji3_people.sh.
        export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FFMPEG_THREADS=4
        ckpt="$shared/ckpt"
        source "$(dirname "${BASH_SOURCE[0]}")/stages.sh"
        if [[ $1 == people-trial ]]; then
            started=$(date +%s)
            stage people observe --output "$out/observations" --allmatch "$data" --part "${2%%-*}" --clip "$2"
            "$root/venv/bin/python" -u -m src.tasks.mono_scene_fm.allmatch.people_cost \
                "$out/observations/$2" --inputs "$data/inputs" --started "$started" --output "$out/cost.json"
        else
            if [[ -n $3 ]]; then cp -rp "$prior/observations" "$out/observations"; fi
            stage people observe --output "$out/observations" --allmatch "$data" --part "$2"
        fi
        ;;
    *) exit 2 ;;
esac

#!/usr/bin/env bash
# The GPU stages of match_poses on a match of the standard pipeline.
#   match_people.sh people MATCH undecided-split   DINO and ViTPose-H, for recorded_clips
#   match_people.sh check MATCH MODEL [undecided-split]   is it the model of the boxes?
#   match_people.sh drawn MATCH MODEL [undecided-split]   skeletons in the drawn boxes
#   match_people.sh bodies MATCH RUNTIME [undecided-split]   HMR2 and GVHMR
#   match_people.sh bodies-trial MATCH RUNTIME CLIP       one clip, to compare runtimes
# data/MATCH of the work root holds the inputs: ``build`` (the output of match_pipeline),
# ``media`` (the match with its videos), ``ckpt`` (weights, and the engines of this GPU),
# ``cameras.json``, then ``boxes`` or ``players`` of match_players. ``poses`` is there
# only if every box was read again by another model. For ``recorded_clips``, ``build`` is
# the record. The result of ``people`` goes into it before the later stages.
# ``check`` takes seconds and no GPU. Run it before ``drawn`` waits for one.
set -euo pipefail
umask 077
[[ ${2:-} =~ ^match_[0-9]{3}$ ]] || exit 2
root=${TENNIS_MEIJI_IA_ROOT:?}
what=$1
if [[ $what != check ]]; then
    : "${LSB_JOBID:?}" "${TENNIS_LAB_DINO_EXTENSION:?}"
    [[ ${LSB_QUEUE:-} == gpu ]] || exit 2
    out=${TENNIS_MEIJI_IA_OUTPUT_DIR:?}
fi
in="$root/data/$2"
ckpt="$in/ckpt"
match=(--match "$in/build" --media "$in/media" --cameras "$in/cameras.json")
[[ ! -e $in/poses ]] || match+=(--poses "$in/poses")
case "$what" in
    people) split=${3:-} ;;
    check | drawn) match+=(--model "${3:?}" --boxes "$in/boxes"); split=${4:-} ;;
    bodies) match+=(--runtime "${3:?}" --players "$in/players"); split=${4:-} ;;
    bodies-trial)
        [[ ${4:-} =~ ^clip_[0-9]{3}$ ]] || exit 2
        match+=(--runtime "$3" --players "$in/players" --clip "$2-$4"); split= ;;
    *) exit 2 ;;
esac
# The caller names a match whose split nobody has decided. Nothing here decides it.
case "$split" in
    undecided-split) match+=(--undecided-split "$2") ;;
    '') ;;
    *) exit 2 ;;
esac
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FFMPEG_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
source "$(dirname "${BASH_SOURCE[0]}")/stages.sh"
if [[ $what == people ]]; then
    [[ -n $split ]] || exit 2
    stage people observe --output "$out/observations" \
        --clips "$in/build" --media "$in/media" --undecided-split "$2"
    exit
fi
if [[ $what == check ]]; then
    CUDA_VISIBLE_DEVICES='' stage match_poses check "${match[@]}"
    exit
fi
stage match_poses "${what%-trial}" "${match[@]}" --output "$out/$what"

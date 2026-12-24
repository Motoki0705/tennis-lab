#!/usr/bin/env bash
# E021 and E027. Check all train inputs before submission, then recheck the pin inside LSF.
set -euo pipefail
umask 077
[[ ${1:-} =~ ^(check|run)$ && ( $# == 2 || ( $# == 3 && $3 == --ball-ray ) ) ]] || exit 2
variant=("${@:3}")
root=${TENNIS_MEIJI_IA_ROOT:?}
base="/hpc_share/$USER"
python_bin="$root/venv/bin/python"
synth="$root/e021/synth-2048"
digest=f5801970c8c574e9f2bdcdaf7f308bd08ba456ce9d0407c4482efca2b891318a
data="$base/data/4891-match001-v1"
ball="$data/mono_scene_fm/match001-v1/m001-ball-i935-v1"
teacher="$base/data/mono_scene_fm/match001-v1/teacher"
ckpt="$base/ckpt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
if [[ $1 == run ]]; then
    : "${LSB_JOBID:?}" "${TENNIS_MEIJI_IA_DRIVE_OUTPUTS:?}" "${TENNIS_MEIJI_IA_OUTPUT_DIR:?}"
    [[ ${LSB_QUEUE:-} == gpu ]] || exit 2
fi
printf '%s  %s\n' "$digest" "$synth/manifest.json" | sha256sum --check -
resume=()
if [[ -n $2 ]]; then
    [[ $2 =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}$ ]] || exit 2
    previous="$root/runs/$2/result-files/training"
    for step in 6000 5000 4000 3000 2000 1000; do
        if [[ -f "$previous/step-$step.pt" ]]; then
            resume=(--resume "$previous/step-$step.pt")
            break
        fi
    done
    if (( ! ${#resume[@]} )); then
        echo "No pilot checkpoint in $previous" >&2
        exit 1
    fi
fi

module=src.tasks.mono_scene_fm.scripts.synthetic
real=(--data "$data" --teacher-dir "$teacher" --ball-dir "$ball")
if [[ $1 == check ]]; then
    CUDA_VISIBLE_DEVICES="" exec "$python_bin" -m "$module" check --dataset "$synth" \
        --digest "$digest" --ckpt "$ckpt" "${real[@]}" "${resume[@]}" "${variant[@]}"
fi

out=$TENNIS_MEIJI_IA_OUTPUT_DIR
work="$out/training"
common=(--device cuda --ckpt "$ckpt" "${variant[@]}")
if [[ ${resume[1]:-} == */step-6000.pt ]]; then
    # Scoring was interrupted. train --resume rejects a completed schedule.
    mkdir "$work"
    cp "$previous"/{config.json,metrics.jsonl,step-6000.pt} "$work/"
else
    "$python_bin" -u -m "$module" train --dataset "$synth" --output "$work" "${common[@]}" "${resume[@]}"
fi
"$python_bin" -u -m "$module" score --checkpoint "$work/step-6000.pt" \
    "${real[@]}" "${common[@]}" --output "$out/score.json"
mv "$work"/{config.json,metrics.jsonl,step-6000.pt} "$out/"
# Discard only this attempt's intermediate checkpoints after successful scoring.
rm -f "$work"/step-{1,2,3,4,5}000.pt
rmdir "$work"

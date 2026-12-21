#!/usr/bin/env bash
# A new, exclusive attempt per stage. The optional RUN_ID always identifies training.
set -euo pipefail
umask 077
usage() {
    echo 'usage: bash submit_fm.sh plan|submit s3|s3time|s4|train|evaluate|visualize FEATURES TEACHER CONFIG [RUN_ID [CLIP-CAMERA ...]]' >&2
    exit 2
}
[[ $# -ge 5 && $1 =~ ^(plan|submit)$ ]] || usage
mode=$1
shift
for component in "$2" "$3" "$4"; do
    [[ $component =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || usage
done
if (( $# >= 5 )); then
    [[ $5 =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}$ ]] || usage
fi
resume=()
case "$1" in
    s3|train)
        purpose=train
        minutes=360
        [[ $1 != s3 ]] || minutes=30
        (( $# <= 5 )) || usage
        if [[ $# == 5 ]]; then resume=(--resume-of "$5"); fi ;;
    s3time) minutes=30; [[ $# == 4 ]] || usage ;;
    s4) purpose=evaluate; minutes=20; [[ $# == 5 ]] || usage ;;
    evaluate) purpose=evaluate; minutes=90; [[ $# == 5 ]] || usage ;;
    visualize)
        purpose=visualize
        minutes=45
        (( $# >= 6 )) || usage
        for name in "${@:6}"; do [[ $name =~ ^clip_[0-9]{3}-cam[0-3]$ ]] || usage; done ;;
    *) usage ;;
esac
task=src/tasks/mono_scene_fm
[[ -f "$task/configs/$4.json" ]] || usage
if [[ $1 == s3 || $1 == s4 ]]; then
    [[ $4 == fm_smoke ]] || usage
else
    [[ $4 != fm_smoke ]] || usage
fi
export TENNIS_MEIJI_IA_ROOT="${TENNIS_MEIJI_IA_ROOT:-/hpc_share/$USER/qwen4-4891}"
remote=.agents/skills/tennis-meiji-ia/scripts/remote
outputs=(--)
if [[ $1 != s3time ]]; then
    outputs=(--outputs "outputs/mono_scene_fm/$purpose/fm-$1" -- bash "$remote/run_with_outputs.sh")
fi
commit=$(git rev-parse HEAD)
command=(bash "$remote/submit.sh" --session mono-fm-4891 --issue 4891 --provider codex
    --commit "$commit" --cpus 1 --gpu-wait 15m --mem 96G --wall-minutes "$minutes" "${resume[@]}"
    "${outputs[@]}" env PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
    "$TENNIS_MEIJI_IA_ROOT/venv/bin/python" -u -m src.tasks.mono_scene_fm.scripts.flow "$@")
if [[ $mode == plan ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi
git ls-files --error-unmatch "$task/configs/$4.json" >/dev/null
[[ -z "$(git status --porcelain --untracked-files=no)" ]]
nvidia-smi
jobs=$(bjobs -u all -q gpu -noheader -o 'jobid stat' 2>&1)
printf '%s\n' "$jobs"
if grep -Eq '(^|[[:space:]])(RUN|PEND|PROV|WAIT|UNKWN)([[:space:]]|$)' <<< "$jobs"; then
    echo 'Check gpu queue before submission' >&2
    exit 1
fi
pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z $pids ]] || { echo 'GPU in use' >&2; exit 1; }
exec "${command[@]}"

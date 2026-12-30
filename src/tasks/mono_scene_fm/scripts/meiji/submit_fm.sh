#!/usr/bin/env bash
# A new, exclusive attempt per stage. The optional RUN_ID always identifies training.
set -euo pipefail
umask 077
usage() {
    echo 'usage: bash submit_fm.sh plan|submit s3|s3time|s4|train|evaluate|visualize|probe FEATURES TEACHER CONFIG [RUN_ID [CLIP-CAMERA ...]]
       bash submit_fm.sh plan|submit train-group|time-group TEACHER PARALLEL --feature-placement gpu|pinned|host NAME[@RUN_ID] ...
       bash submit_fm.sh plan|submit evaluate-group TEACHER PARALLEL [--web-val] [--meiji-val] NAME@RUN_ID ...
       PARALLEL is 1 with host and with evaluate-group: their processes read for themselves
       allmatch-v1 only, before NAME: --read-limit MB_PER_SECOND from the shared disk (150)' >&2
    exit 2
}
[[ $# -ge 5 && $1 =~ ^(plan|submit)$ ]] || usage
mode=$1
shift
task=src/tasks/mono_scene_fm
resume=()
gpu_mode=()
expandable=True
memory=96G
module=flow
if [[ $1 == probe ]]; then
    [[ $# == 4 && $2 == configured && $3 =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ && $4 =~ ^(e003c|e005-(dinov3|vjepa|da3)-fm)$ ]] || usage
    config="$task/configs/experiments.json"
    purpose=evaluate
    minutes=20
elif [[ $1 == *-group ]]; then
    module=group
    config="$task/configs/experiments.json"
    [[ $2 =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ && $3 =~ ^[123]$ ]] || usage
    names=("${@:4}")
    placement=host
    if [[ $1 != evaluate-group ]]; then
        [[ $# -ge 6 && $4 == --feature-placement && $5 =~ ^(gpu|pinned|host)$ ]] || usage
        names=("${@:6}")
        placement=$5
    else
        while [[ ${names[0]:-} =~ ^--(web|meiji)-val$ ]]; do names=("${names[@]:1}"); done
    fi
    if [[ $2 == allmatch-v1 && ${names[0]:-} == --read-limit ]]; then
        [[ ${names[1]:-} =~ ^[1-9][0-9]*$ ]] || usage
        names=("${names[@]:2}")
    fi
    [[ ${#names[@]} -ge 1 ]] || usage
    # The limit of training/disk.py holds for one process.
    [[ $placement != host || $3 == 1 ]] || usage
    # The producer needs a CUDA context for IPC or host registration.
    if [[ $3 != 1 || $placement != host ]]; then gpu_mode=(--gpu-mode shared); fi
    if [[ $placement == gpu ]]; then expandable=False; fi
    memory=192G
    # training/pinned.py refuses to start above its JOB_BYTES, 256 GB.
    if [[ $placement == pinned ]]; then memory=256G; fi
    case "$1" in
        time-group)
            # Pinned first reads and verifies every shared grid: 126 GB took 15 minutes.
            # The largest trial also stops and restarts a short run, about 3 minutes.
            minutes=45
            if [[ $placement != pinned ]]; then minutes=15 memory=96G; fi
            [[ ${#names[@]} == 1 ]] || usage ;;
        train-group) purpose=train; minutes=600 ;;
        evaluate-group) purpose=evaluate; minutes=240 ;;
        *) usage ;;
    esac
    # The run on all matches has its job for itself, and is timed at its start.
    # 48 hours hold the reading of 508 GB, that check and all of its updates.
    if [[ $2 == allmatch-v1 ]]; then
        [[ $1 != time-group && $3 == 1 && ${#names[@]} == 1 ]] || usage
        if [[ $1 == train-group ]]; then
            [[ $placement == pinned ]] || usage
            # Some of its grids are on the GPU, and shared from there as in gpu above.
            expandable=False
            minutes=2880
        fi
    fi
    previous=
    declare -A seen=()
    for item in "${names[@]}"; do
        [[ $item =~ ^([a-z0-9][a-z0-9_-]*)(@([0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}))?$ ]] || usage
        name=${BASH_REMATCH[1]}
        run=${BASH_REMATCH[3]:-}
        [[ ! -v seen[$name] ]] || usage
        seen[$name]=1
        [[ $1 != evaluate-group || -n $run ]] || usage
        [[ $1 != time-group || -z $run ]] || usage
        if [[ $1 == train-group && -n $run ]]; then
            [[ -z $previous || $previous == "$run" ]] || usage
            previous=$run
            resume=(--resume-of "$run")
        fi
    done
    python_bin="${TENNIS_MEIJI_IA_ROOT:-/hpc_share/$USER/qwen4-4891}/venv/bin/python"
    if [[ $mode == plan && -x .venv/bin/python ]]; then python_bin=.venv/bin/python; fi
    # One group reads one teacher directory, named after its version.
    "$python_bin" -B -c 'import json,sys
config,stage,teacher,*items=sys.argv[1:]
runs=json.load(open(config))["runs"]
names=[i.split("@")[0] for i in items]
if not all(n in runs for n in names): sys.exit("Unknown experiment")
options=[o for n in names for o in (runs[n][3:] or [{}])]
common=teacher if teacher.startswith("m001-common-") else None
if stage!="evaluate-group" and {o.get("teacher_version") for o in options}!={common}: sys.exit("TEACHER is not the teacher_version of every run")
if {"allmatch_version" in o for o in options}!={teacher=="allmatch-v1"}: sys.exit("Runs on all matches, and no others, read allmatch-v1")' \
        "$config" "$1" "$2" "${names[@]}" || usage
else
    for component in "$2" "$3" "$4"; do
        [[ $component =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || usage
    done
    if (( $# >= 5 )); then
        [[ $5 =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}$ ]] || usage
    fi
    case "$1" in
        s3|train)
            purpose=train
            minutes=600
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
    config="$task/configs/$4.json"
    [[ -f "$config" ]] || usage
    if [[ $1 == s3 || $1 == s4 ]]; then
        [[ $4 == fm_smoke ]] || usage
    else
        [[ $4 != fm_smoke ]] || usage
    fi
fi
export TENNIS_MEIJI_IA_ROOT="${TENNIS_MEIJI_IA_ROOT:-/hpc_share/$USER/qwen4-4891}"
remote=.agents/skills/tennis-meiji-ia/scripts/remote
outputs=(--)
if [[ $1 != s3time && $1 != time-group ]]; then
    outputs=(--outputs "outputs/mono_scene_fm/$purpose/fm-$1" -- bash "$remote/run_with_outputs.sh")
fi
commit=$(git rev-parse HEAD)
command=(bash "$remote/submit.sh" --session mono-fm-4891 --issue 4891 --provider codex
    --commit "$commit" --cpus 1 --gpu-wait 15m --mem "$memory" --wall-minutes "$minutes" "${resume[@]}"
    "${gpu_mode[@]}" "${outputs[@]}" env PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "PYTORCH_ALLOC_CONF=expandable_segments:$expandable"
    "$TENNIS_MEIJI_IA_ROOT/venv/bin/python" -u -m "src.tasks.mono_scene_fm.scripts.$module" "$@")
if [[ $mode == plan ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi
git ls-files --error-unmatch "$config" >/dev/null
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

#!/usr/bin/env bash
# Plan anywhere. Submit one stage from a clean checkout of the committed revision on meiji-ia.
set -euo pipefail
umask 077
purpose=generate
issue=4891
memory=192G
later=()
after=()
source_run=  # whose checkpoint the job needs, and the directory of such trainings
source_training=
trained_in=()  # --trained-in TRAINING, if that training had other conditions, too
gpu_mode=()
run_id='^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}$'
# A training of selfcorrect/job.py: the parent holds the grids, and its child trains on them
# beside it. They have their RAM within minutes, so LSF need not keep it for them for long.
training() {
    purpose=train; minutes=2880; script=e035_run.sh
    gpu_mode=(--gpu-mode shared); later=(--mem-later 40G@90m)
    args=(train "$1" ${prior:+--resume "$prior"} "${trained_in[@]}")
}
if [[ ${2:-} =~ ^(e021|e027)$ ]]; then
    [[ $# -ge 3 && $# -le 4 && $1 =~ ^(plan|submit)$ && $3 == pilot ]] || exit 2
    [[ $# == 3 || -n $4 ]] || exit 2
    minutes=60
    script=pilot.sh
    prior=${4:-}
    args=(run "$prior")
    experiment="$2-pilot"
    if [[ $2 == e027 ]]; then args+=(--ball-ray); fi
elif [[ ${2:-} == e020 ]]; then
    [[ $# -ge 3 && $# -le 4 && $1 =~ ^(plan|submit)$ && $3 =~ ^(val|a512|a768|a1024|b1024)$ ]] || exit 2
    minutes=100
    if [[ $3 == b1024 ]]; then minutes=160; fi
    script=hires.sh
    prior=${4:-}
    args=("$3" "$prior")
    experiment="e020-$3"
elif [[ ${2:-} == e026 ]]; then
    [[ $# -ge 3 && $# -le 4 && $1 =~ ^(plan|submit)$ && $3 == vjepa ]] || exit 2
    minutes=90
    script=feature_env.sh
    prior=${4:-}
    args=(all vjepa web)
    experiment=e026-vjepa-web
elif [[ ${2:-} == e028 ]]; then
    # The trials read three clips. Run them first, at the same commit.
    [[ $# -ge 3 && $# -le 4 && $1 =~ ^(plan|submit)$ && $3 =~ ^((vjepa|ball|people)(-trial)?|bodies|fills)$ ]] || exit 2
    minutes=180
    if [[ $3 == *-trial ]]; then minutes=30; fi
    prior=${4:-}
    case "$3" in
        people|people-trial|bodies|fills)
            script=meiji3_people.sh
            args=("$3" "$prior")
            case "$3" in people) minutes=360 ;; *) minutes=45 ;; esac ;;
        vjepa) script=feature_env.sh; args=(all vjepa meiji3) ;;
        vjepa-trial) script=feature_env.sh; args=(subset vjepa meiji3) ;;
        *) script=meiji3_ball.sh; args=("$3" "$prior") ;;
    esac
    experiment="e028-$3"
elif [[ ${2:-} == allmatch ]]; then
    # submit.sh plan|submit allmatch vjepa PART
    # submit.sh plan|submit allmatch ball|people PART [EARLIER_RUN_ID]
    # submit.sh plan|submit allmatch people-trial CLIP
    # PART is a match, or a share of its clips such as match_003-2of4. Features continue
    # by themselves: the same PART at the same commit skips the finished views.
    [[ $1 =~ ^(plan|submit)$ && $# -ge 4 && $# -le 5 ]] || exit 2
    part='^match_00[2367](-[1-9]of[2-9])?$'
    prior=${5:-}
    case "$3" in
        vjepa) minutes=180; [[ $4 =~ $part && $# == 4 ]] || exit 2 ;;
        ball) minutes=90; [[ $4 =~ $part ]] || exit 2 ;;
        # match_006 has the observations of DINO and ViTPose-H already.
        people) minutes=240; [[ $4 =~ $part && $4 != match_006* ]] || exit 2 ;;
        # The clip with many people whose boxes allmatch/people_cost.py compares.
        people-trial) minutes=40; [[ $4 == match_003-clip_020 && $# == 4 ]] || exit 2 ;;
        *) exit 2 ;;
    esac
    if [[ $3 == vjepa ]]; then
        script=feature_env.sh
        args=(all vjepa allmatch "$4")
    else
        script=allmatch.sh
        args=("$3" "$4" "$prior")
    fi
    experiment="allmatch-$3-$4"
elif [[ ${2:-} == e035 ]]; then
    # submit.sh plan|submit e035 timing|windows|film|vjepab|vjepab-mirrored
    # film and both vjepab read the version that e035_frames.sh makes on the cpu queue.
    # vjepab-mirrored compares its settings with vjepab, so it runs after it. Both
    # continue by themselves at the same commit.
    # submit.sh plan|submit e035 train [RUN_ID to go on with] | evaluate RUN_ID | smoke
    # submit.sh plan|submit e035 geometry RUN_ID EVALUATION
    # submit.sh plan|submit e035 halfway RUN_ID UPDATES SHA256 --after RUN_ID
    # submit.sh plan|submit e035 curves|causes|lasting RUN_ID --after RUN_ID
    # geometry is an evaluation with the projected points and without the drawings. It
    # waits for EVALUATION, that of the same weights with all samplers, and leaves more
    # of the views to look at in it. halfway takes the weights after fewer updates, and
    # curves all that were kept of the training RUN_ID, see selfcorrect/curves.py. causes
    # asks where the gain of a drawing goes, and lasting tries to keep it, see CAUSES and
    # LASTING in selfcorrect/score.py.
    [[ $1 =~ ^(plan|submit)$ ]] || exit 2
    if [[ ${3:-} == geometry ]]; then
        [[ $# == 5 && $4 =~ $run_id && $5 =~ $run_id ]] || exit 2
        after=(--after "$5")
    elif [[ ${3:-} == halfway ]]; then
        [[ $# == 8 && $4 =~ $run_id && $5 =~ ^[1-9][0-9]*$ && $6 =~ ^[0-9a-f]{64}$ &&
           $7 == --after && $8 =~ $run_id ]] || exit 2
        after=(--after "$8")
    elif [[ ${3:-} =~ ^(curves|causes|lasting)$ ]]; then
        [[ $# == 6 && $4 =~ $run_id && $5 == --after && $6 =~ $run_id ]] || exit 2
        after=(--after "$6")
    elif [[ $# == 4 ]]; then
        [[ $3 =~ ^(train|evaluate)$ && $4 =~ $run_id ]] || exit 2
    else
        [[ $# == 3 && $3 != evaluate ]] || exit 2
    fi
    prior=
    case "$3" in
        train) memory=256G; prior=${4:-}; training e035-selfcorrect ;;
        # The same way with few views, in less than half an hour. The check keeps the
        # last half hour of a job free.
        smoke) minutes=90; memory=64G; gpu_mode=(--gpu-mode shared)
            script=e035_run.sh; args=(smoke) ;;
        evaluate) purpose=evaluate; minutes=600; memory=96G
            source_run=$4; source_training=e035-train
            script=e035_run.sh; args=(evaluate e035-selfcorrect "$4" all) ;;
        geometry) purpose=evaluate; minutes=90; memory=64G
            source_run=$4; source_training=e035-train
            script=e035_run.sh
            args=(evaluate e035-selfcorrect "$4" geometry --beside "$5") ;;
        halfway) purpose=evaluate; minutes=90; memory=64G
            source_run=$4; source_training=e035-train
            script=e035_run.sh; args=(evaluate e035-selfcorrect "$4" main --at "$5" "$6") ;;
        curves) purpose=evaluate; minutes=75; memory=64G
            source_run=$4; source_training=e035-train
            script=e035_run.sh; args=(curves e035-selfcorrect "$4") ;;
        causes) purpose=evaluate; minutes=120; memory=64G
            source_run=$4; source_training=e035-train
            script=e035_run.sh; args=(evaluate e035-selfcorrect "$4" causes) ;;
        lasting) purpose=evaluate; minutes=150; memory=64G
            source_run=$4; source_training=e035-train
            script=e035_run.sh; args=(evaluate e035-selfcorrect "$4" lasting) ;;
        timing) minutes=90; script=e035_timing.sh; args=(timing) ;;
        windows|film) minutes=20; script=e035_timing.sh; args=("$3") ;;
        vjepab) minutes=180; script=feature_env.sh; args=(all vjepab allmatch) ;;
        vjepab-mirrored) minutes=180; script=feature_env.sh; args=(all vjepab allmatch-mirrored) ;;
        *) exit 2 ;;
    esac
    experiment="e035-$3"
elif [[ ${2:-} =~ ^e036-([abde]|ae)$ ]]; then
    # submit.sh plan|submit e036-a|b|d|e|ae train MEMORY [--after RUN_ID]
    #     [--resume RUN_ID [--trained-in e036-ae]]
    # submit.sh plan|submit e036-a|b|d|e evaluate RUN_ID main|all [--trained-in e036-ae]
    #     [--after RUN_ID]
    # submit.sh plan|submit e036-d|e evaluate RUN_ID chosen GENERATION
    #     [--trained-in e036-ae] [--after RUN_ID]
    # e036-ae trains A and E in one job. Each has a directory in its outputs. With
    # --trained-in it is evaluated by itself, or goes on alone if the other one broke down.
    # MEMORY is that of the job while it takes the grids. More of it leaves fewer of them
    # on the shared disk and changes nothing else. --after waits in LSF until that run has
    # completed, and never starts if it fails.
    # GENERATION is the one of LASTING in selfcorrect/score.py that was chosen with E035,
    # see E036.md. A draws nothing and has none of them.
    [[ $1 =~ ^(plan|submit)$ && $# -ge 4 ]] || exit 2
    options=("${@:5}")
    if [[ $3 == evaluate ]]; then options=("${@:6}"); fi
    generation=
    if [[ $3 == evaluate && ${5:-} == chosen ]]; then
        generation=${6:-}; options=("${@:7}")
        [[ $2 =~ ^e036-[de]$ && $generation =~ ^steps-(16-draw-every-4-(carried|held-drawn|held-moving)|4-draw-every)$ ]] || {
            echo "Only D and E take one, and by its name: '$2' '$generation'" >&2; exit 2; }
    fi
    prior=
    while [[ ${#options[@]} -gt 0 ]]; do
        [[ ${options[0]} == --trained-in || ${options[1]:-} =~ $run_id ]] || exit 2
        case "${options[0]}" in
            --resume) [[ $3 == train && -z $prior ]] || exit 2; prior=${options[1]} ;;
            --after) [[ ${#after[@]} == 0 ]] || exit 2; after=(--after "${options[1]}") ;;
            --trained-in)
                [[ $2 =~ ^e036-[ae]$ && ${#trained_in[@]} == 0 &&
                   ${options[1]:-} == e036-ae ]] || exit 2
                trained_in=(--trained-in e036-ae) ;;
            *) exit 2 ;;
        esac
        options=("${options[@]:2}")
    done
    [[ $3 == evaluate || -n $prior || ${#trained_in[@]} == 0 ]] || exit 2
    case "$3" in
        train) memory=$4; [[ $memory =~ ^(256|288)G$ ]] || exit 2; training "$2" ;;
        evaluate) [[ $4 =~ $run_id && ${5:-} =~ ^(main|all|chosen)$ && $2 != e036-ae ]] || exit 2
            # Nothing is drawn in A, so there are no other intervals to draw at.
            [[ $2 != e036-a || $5 == main ]] || exit 2
            purpose=evaluate; minutes=600; memory=96G
            source_run=$4; source_training="${trained_in[1]:-$2}-train"
            if [[ -n $generation ]]; then minutes=90; memory=64G; fi
            script=e035_run.sh
            args=(evaluate "$2" "$4" "$5" ${generation:+--generation "$generation"}
                "${trained_in[@]}") ;;
        *) exit 2 ;;
    esac
    experiment="$2-$3${generation:+-chosen}"
elif [[ ${2:-} == e037 ]]; then
    # submit.sh plan|submit e037 fixed RUN_ID PREDICTIONS ESTIMATES NAME...
    # The finished network of the training RUN_ID with the features as each scheme NAME
    # gives them back, see compression/fixed.py. PREDICTIONS and ESTIMATES are the two
    # evaluations of it that the stored features have to make again. Qc needs a copy of
    # steps.safetensors of the small comparison where --steps says.
    # submit.sh plan|submit e037 held-out RUN_ID PREDICTIONS ESTIMATES NAME
    # The same on match_006 for the one scheme that was chosen, to report and not to choose.
    # submit.sh plan|submit e037 short RUN_ID NAME [MB_PER_S]
    # Three short trainings side by side, one of them with the features of NAME, from the
    # first weights and from those of RUN_ID after 40,000 updates, see compression/short.py.
    # MB_PER_S is for all reads of the job, if others read at the same time.
    [[ $1 =~ ^(plan|submit)$ && ${4:-} =~ $run_id ]] || exit 2
    issue=5089; purpose=evaluate; source_run=$4; source_training=e035-train
    prior=
    script=e035_run.sh
    case "${3:-}" in
        fixed) [[ $# -ge 7 && $5 =~ $run_id && $6 =~ $run_id ]] || exit 2
            names=("${@:7}"); minutes=110; memory=64G
            args=(fixed "$4" "${names[@]}" --predictions "$5" --estimates "$6") ;;
        held-out) [[ $# -eq 7 && $5 =~ $run_id && $6 =~ $run_id && $7 != Qc ]] || exit 2
            names=("$7"); minutes=45; memory=64G
            args=(fixed "$4" "$7" --predictions "$5" --estimates "$6" --held-out) ;;
        short) [[ $# -ge 5 && $# -le 6 && ${6:-150} =~ ^([1-9][0-9]|1[0-4][0-9]|150)$ ]] || exit 2
            names=("$5"); minutes=175; memory=160G
            args=(short "$4" "$5" --mb-per-s "${6:-150}") ;;
        *) exit 2 ;;
    esac
    for name in "${names[@]}"; do [[ $name =~ ^[A-Z][A-Za-z0-9-]*$ ]] || exit 2; done
    if [[ $3 == fixed && " ${names[*]} " == *" Qc "* ]]; then
        args+=(--steps "${TENNIS_MEIJI_IA_ROOT:-/hpc_share/$USER/qwen4-4891}/cache/e037-steps.safetensors")
    fi
    experiment="e037-$3"
elif [[ ${2:-} == e038 ]]; then
    # submit.sh plan|submit e038 check [--after RUN_ID]
    # submit.sh plan|submit e038 pilot|train [--resume RUN_ID] [--after RUN_ID]
    # submit.sh plan|submit e038 gradients RUN_ID_OF_THE_PILOT [--after RUN_ID]
    # See rollout/job.py. check needs about an hour. pilot measures the gradients, too.
    [[ $1 =~ ^(plan|submit)$ && ${3:-} =~ ^(check|pilot|gradients|train)$ ]] || exit 2
    issue=5081
    prior=
    options=("${@:4}")
    if [[ $3 == gradients ]]; then
        [[ ${4:-} =~ $run_id ]] || exit 2
        options=("${@:5}")
    fi
    while [[ ${#options[@]} -gt 0 ]]; do
        [[ ${options[1]:-} =~ $run_id ]] || exit 2
        case "${options[0]}" in
            --resume) [[ $3 =~ ^(pilot|train)$ && -z $prior ]] || exit 2
                prior=${options[1]} ;;
            --after) [[ ${#after[@]} == 0 ]] || exit 2; after=(--after "${options[1]}") ;;
            *) exit 2 ;;
        esac
        options=("${options[@]:2}")
    done
    case "$3" in
        check) minutes=90; memory=64G; gpu_mode=(--gpu-mode shared)
            script=e035_run.sh; args=(e038 check); experiment=e038-rollout-check ;;
        gradients) minutes=180; memory=40G; gpu_mode=(--gpu-mode shared)
            script=e035_run.sh; args=(e038 gradients "$4")
            experiment=e038-pilot-gradients ;;
        pilot) memory=256G; training e038; minutes=480
            args=(e038 pilot ${prior:+--resume "$prior"}); experiment=e038-pilot-train ;;
        train) memory=256G; training e038
            args=(e038 train ${prior:+--resume "$prior"})
            experiment=e038-rollout-train ;;
    esac
elif [[ ${2:-} == match ]]; then
    # submit.sh plan|submit match people MATCH undecided-split
    # submit.sh plan|submit match drawn MATCH MODEL [undecided-split]
    # submit.sh plan|submit match bodies MATCH RUNTIME [undecided-split]
    # submit.sh plan|submit match bodies-trial MATCH RUNTIME CLIP
    [[ $1 =~ ^(plan|submit)$ && ${4:-} =~ ^match_[0-9]{3}$ ]] || exit 2
    case "${3:-}" in
        people) minutes=90; [[ $# == 5 && $5 == undecided-split ]] || exit 2 ;;
        drawn) minutes=30; [[ ${5:-} =~ ^(rtmpose-x|vitpose-h)$ ]] || exit 2 ;;
        bodies | bodies-trial) minutes=60; [[ ${5:-} =~ ^(pytorch|match-build)$ ]] || exit 2 ;;
        *) exit 2 ;;
    esac
    if [[ $3 == bodies-trial ]]; then
        [[ $# == 6 && $6 =~ ^clip_[0-9]{3}$ ]] || exit 2
    else
        [[ $# == 5 || ($# == 6 && $6 == undecided-split) ]] || exit 2
    fi
    script=match_people.sh
    prior=
    args=("${@:3}")
    experiment="$4-$3"
elif [[ ${3:-} =~ ^(q35|q38|dinov3|vjepa|da3)$ ]]; then
    [[ $# -ge 3 && $# -le 4 && $1 =~ ^(plan|submit)$ ]] || exit 2
    case "$2" in
        smoke) minutes=45 ;;
        subset|extremes) minutes=60 ;;
        all) minutes=240 ;;
        *) exit 2 ;;
    esac
    script=feature_env.sh
    args=("$2" "$3")
    experiment="$3-$2"
    prior=${4:-}
else
    if [[ $# -lt 4 || $# -gt 5 || ! $1 =~ ^(plan|submit)$ ||
          ! $3 =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ || ! $4 =~ ^(1024|2048|4096)$ ]]; then
        echo 'usage: bash submit.sh plan|submit s0|s1|s1diag|s2|all VERSION CHUNK [RESUME_RUN_ID]' >&2
        exit 2
    fi
    case "$2" in
        s0) minutes=30 ;;
        s1) minutes=45 ;;
        s1diag) [[ $4 == 1024 ]] || exit 2; minutes=60 ;;
        s2) minutes=90 ;;
        all) minutes=300 ;;
        *) exit 2 ;;
    esac
    script=job.sh
    args=("$2" "$3" "$4")
    experiment="qwen4-$2"
    prior=${5:-}
fi
export TENNIS_MEIJI_IA_ROOT="${TENNIS_MEIJI_IA_ROOT:-/hpc_share/$USER/qwen4-4891}"
remote=.agents/skills/tennis-meiji-ia/scripts/remote
commit=$(git rev-parse HEAD)
resume=()
if [[ -n $prior ]]; then
    [[ $prior =~ $run_id ]] || exit 2
    resume=(--resume-of "$prior")
fi
if [[ $purpose == train && -n $prior ]]; then
    source_run=$prior
    source_training=$experiment
    if [[ ${#trained_in[@]} -gt 0 ]]; then source_training="${trained_in[1]}-train"; fi
fi
if [[ -n $source_run ]]; then
    # The job finds no checkpoint of another training, and refuses that of another commit.
    # Better to know before it waits.
    record="$TENNIS_MEIJI_IA_ROOT/runs/$source_run/record/status.json"
    if [[ -f $record ]]; then
        { read -r trained; read -r outputs; } < <(python3 -c '
import json, sys
doc = json.load(open(sys.argv[1]))
print(doc["git"]["commit"], doc["outputs"]["drive_path"], sep="\n")' "$record")
        if [[ $outputs != "outputs/mono_scene_fm/train/$source_training/$source_run" ]]; then
            echo "$source_run has $outputs, not a $source_training" >&2
            exit 1
        fi
        if [[ $purpose == train && $trained != "$commit" ]]; then
            echo "$source_run ran at $trained, and this is $commit. Go on from a checkout of that commit" >&2
            exit 1
        fi
    else
        echo "No record of $source_run here. The job itself looks for it, before it reads the grids" >&2
    fi
fi
# The gpu queue has one job slot per host. A job of more CPUs never starts.
command=(bash "$remote/submit.sh"
    --session mono-fm-4891 --issue "$issue" --provider codex --commit "$commit"
    --cpus 1 --gpu-wait 15m --mem "$memory" "${later[@]}" --wall-minutes "$minutes" "${resume[@]}"
    "${after[@]}" "${gpu_mode[@]}" --outputs "outputs/mono_scene_fm/$purpose/$experiment"
    -- bash "$remote/run_with_outputs.sh" bash "src/tasks/mono_scene_fm/scripts/meiji/$script" "${args[@]}")
if [[ $1 == plan ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi
[[ -z "$(git status --porcelain --untracked-files=no)" ]]
if [[ $script == pilot.sh ]]; then
    bash "src/tasks/mono_scene_fm/scripts/meiji/$script" check "${args[@]:1}"
fi
if [[ ${#after[@]} -gt 0 ]]; then
    # The GPU may be in use now, by the run before this one. LSF starts them in turn.
    exec "${command[@]}"
fi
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

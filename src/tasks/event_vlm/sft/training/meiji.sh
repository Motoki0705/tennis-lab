#!/usr/bin/env bash
# Submit or run one A1 training segment through the meiji-ia LSF wrapper.
set -euo pipefail
umask 077
export TENNIS_MEIJI_IA_ROOT="${TENNIS_MEIJI_IA_ROOT:-/hpc_share/$USER/train-3445}"
root="$TENNIS_MEIJI_IA_ROOT"
training=src/tasks/event_vlm/sft/training
model="${SFT_MODEL:-M4}"
case "$model" in
    M2) issue=3585; prepared="$root/inputs/m2-train-prepared-split" ;;
    M4) issue=3445; prepared="$root/inputs/train-prepared-split" ;;
    *) echo 'SFT_MODEL must be M2 or M4' >&2; exit 2 ;;
esac
experiment="${model,,}-a1"
answer_format="${SFT_ANSWER_FORMAT:-tool_call}"
case "$answer_format" in
    json|tool_call) ;;
    *) echo 'SFT_ANSWER_FORMAT must be json or tool_call' >&2; exit 2 ;;
esac
text_receipt="$prepared/$answer_format/receipt.json"

case "${1:-}" in
    submit)
        commit="${2:?usage: bash meiji.sh submit <full commit> [training options]}"
        shift 2
        checkout=$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
        if [[ $(git -C "$checkout" rev-parse HEAD) != "$commit" ]]; then
            echo 'Run meiji.sh from the checkout at the requested commit' >&2
            exit 2
        fi
        if [[ ! -s "$root/inputs/train-bundle/receipt.json" || ! -s "$text_receipt" ]]; then
            echo "Stage the train bundle and prepare the $model input tensors before submission" >&2
            exit 2
        fi
        smoke=false
        for option in "$@"; do
            case "$option" in
                --smoke-examples|--smoke-examples=*) smoke=true ;;
            esac
        done
        if [[ "$answer_format" == json && "$smoke" == false ]]; then
            echo 'Full A1 training requires the shared tool-call format' >&2
            exit 2
        fi
        nvidia-smi
        queue=$(LC_ALL=C bjobs -u all -q gpu -noheader -o 'user stat' 2>&1) || {
            if [[ "$queue" != 'No unfinished job found'* ]]; then
                printf '%s\n' "$queue" >&2
                exit 1
            fi
        }
        printf '%s\n' "$queue"
        running=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
        if [[ -n "$running" ]]; then
            echo 'CUDA device has an active compute process' >&2
            exit 75
        fi
        resume=()
        if [[ -n ${SFT_RESUME_OF:-} ]]; then
            if awk -v owner="$USER" '$1 != owner && $2 == "PEND" {pending=1} END {exit !pending}' <<<"$queue"; then
                echo 'A GPU job from another user is pending' >&2
                exit 75
            fi
            resume=(--resume-of "$SFT_RESUME_OF")
        fi
        exec bash "$checkout/.agents/skills/tennis-meiji-ia/scripts/remote/submit.sh" \
            --session event-vlm-sft --commit "$commit" --provider codex --issue "$issue" \
            --cpus 1 --wall-minutes 720 --gpu-wait 0s \
            --outputs "outputs/event_vlm/sft/$experiment" "${resume[@]}" \
            -- env SFT_MODEL="$model" SFT_ANSWER_FORMAT="$answer_format" bash "$training/meiji.sh" run "$@"
        ;;
    run)
        shift
        : "${LSB_JOBID:?Run inside the submitted LSF job}"
        export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
        export PYTHONPATH="$root/overlay${PYTHONPATH:+:$PYTHONPATH}"
        linear_kernels="$root/linear-kernel:"
        for option in "$@"; do
            if [[ "$option" == --reference-kernels ]]; then
                linear_kernels=''
            fi
        done
        export PYTHONPATH="$linear_kernels$root/flash-attn:$PYTHONPATH"
        receipt="$root/inputs/train-bundle/receipt.json"
        sha256=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["train_manifest_sha256"])' "$receipt")
        prepared_sha256=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["manifest_sha256"])' "$text_receipt")
        commit=$(git rev-parse HEAD)
        exec python -u -m src.tasks.event_vlm.sft train --config "$training/$experiment.json" "$@" \
            --commit "$commit" \
            --cache "$root/cache/hf" --inputs "$root/inputs/train" --manifest-sha256 "$sha256" \
            --prepared-inputs "$prepared" --prepared-sha256 "$prepared_sha256" \
            --answer-format "$answer_format" \
            --output "${TENNIS_MEIJI_IA_OUTPUT_DIR:?}/training" \
            --drive-output "${TENNIS_MEIJI_IA_DRIVE_OUTPUTS:?}/training"
        ;;
    *)
        echo 'usage: bash meiji.sh submit <full commit> [training options]' >&2
        exit 2
        ;;
esac

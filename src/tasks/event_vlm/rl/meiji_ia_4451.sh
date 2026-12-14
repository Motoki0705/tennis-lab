#!/usr/bin/env bash
# Workload for an exclusive meiji-ia LSF job.
set -euo pipefail

: "${LSB_JOBID:?Run inside an LSF job}"
: "${TENNIS_MEIJI_IA_ROOT:?}" "${TENNIS_MEIJI_IA_INPUT_DIR:?}"
: "${TENNIS_MEIJI_IA_OUTPUT_DIR:?}" "${TENNIS_MEIJI_IA_DRIVE_OUTPUTS:?}"

usage() {
    printf 'Usage: %s pilot|train [previous Drive output URI]\n' "$0" >&2
    exit 2
}
(( $# == 1 || $# == 2 )) || usage
mode=$1
case "$mode" in
    pilot) limits=(--smoke-examples 48 --max-rounds 2) ;;
    train) limits=(--max-epochs 1) ;;
    *) usage ;;
esac
# An explicit but empty URI (an unset variable) must not start a new run.
previous=
if (( $# == 2 )); then
    if [[ -z "$2" ]]; then
        printf '%s: the previous Drive output URI is empty\n' "$0" >&2
        exit 2
    fi
    previous=$2
fi
assets="/hpc_share/$USER/eval-3585"
source_tree=$(git rev-parse --show-toplevel)
commit=$(git rev-parse HEAD)
output=$TENNIS_MEIJI_IA_OUTPUT_DIR
bundle="$TENNIS_MEIJI_IA_INPUT_DIR/db-qa-train-v2"
pins="$output/inputs.json"
base="$assets/preparation/mixed-3696/merged/epoch-03"
hf_cache="$assets/cache/hf"
config="$source_tree/src/tasks/event_vlm/rl/m2-thinking-grpo-5120.json"
export HF_HOME="$assets/cache/hf-home" HF_HUB_CACHE="$hf_cache" HF_HUB_OFFLINE=1
export HF_MODULES_CACHE="$assets/cache/vllm-modules"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_CACHE_ROOT="$assets/cache/vllm"
export VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_WORKSPACE_BASE="$assets/cache/vllm"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

train_python() {
    PYTHONPATH="$source_tree:$assets/linear-kernel:$assets/flash-attn:$assets/overlay" \
        "$assets/venv/bin/python" -u "$@"
}
vllm_python() {
    PYTHONPATH="$source_tree" "$assets/vllm-venv/bin/python" -u "$@"
}

train_python -m src.tasks.event_vlm.rl meiji-4451 prepare \
    --assets "$assets" --output "$bundle" > "$pins"
if [[ -n "$previous" ]]; then
    train_python -m src.tasks.event_vlm.rl meiji-4451 restore \
        --remote-dir "$previous" --output "$output"
fi
common=(
    --config "$config"
    --prepared-inputs "$assets/inputs/m2-mixed-3696-prepared"
    --prepared-sha256 "$(jq -er '.prepared_sha256' "$pins")"
    --inputs "$assets/inputs/train" --manifest-sha256 "$(jq -er '.a1_manifest_sha256' "$pins")"
    --db-qa-jsonl "$assets/inputs/mixed-3696/db_qa_dataset/train_balanced.jsonl"
    --base-checkpoint "$base" --cache "$hf_cache"
)
bundle_sha=$(jq -er '.db_qa_v2_bundle_sha256' "$pins")

while true; do
    plan=$(train_python -m src.tasks.event_vlm.rl plan-round "${common[@]}" \
        --db-qa-bundle-sha256 "$bundle_sha" --output "$output" "${limits[@]}")
    if jq -e '.done' <<<"$plan" >/dev/null; then
        break
    fi
    plan_file=$(jq -er '.plan_file' <<<"$plan")
    round_dir=$(jq -er '.round_dir' <<<"$plan")
    rollouts=$(jq -er '.rollouts_file' <<<"$plan")
    round_number=$(jq -er '.round_number' <<<"$plan")
    printf 'Round %s rollout start at %s\n' "$round_number" "$(date -u +%FT%TZ)"
    vllm_python -m src.tasks.event_vlm.rl rollout-vllm "${common[@]}" \
        --db-qa-bundle "$bundle" --db-qa-bundle-sha256 "$bundle_sha" \
        --allow-repacked-v2-bundle --plan-file "$plan_file" --output "$round_dir" \
        --batch-size 32 --max-num-batched-tokens 32768
    printf 'Round %s update start at %s\n' "$round_number" "$(date -u +%FT%TZ)"
    train_python -m src.tasks.event_vlm.rl train-round "${common[@]}" \
        --plan-file "$plan_file" --rollouts "$rollouts" --output "$output" \
        --commit "$commit" --checkpointing full --sample-log-every 16 \
        --drive-output "$TENNIS_MEIJI_IA_DRIVE_OUTPUTS" --drive-sync-every-rounds 1
done

if [[ "$mode" == train ]]; then
    state="$output/round_state.json"
    jq -e '.completed_rounds == 20 and .latest_step == 632 and .latest_epoch_completed == 1' "$state" >/dev/null
    checkpoint=$(jq -er '.latest_checkpoint' "$state")
    train_python -m src.tasks.event_vlm.rl merge-adapter --model M2 \
        --cache "$hf_cache" --base-checkpoint "$base" --checkpoint "$checkpoint" \
        --checkpoint-sha256 "$(jq -er '.latest_checkpoint_sha256' "$state")" \
        --output "$output/merged/epoch-01"
    if ! jq -e '.drive_synced' "$state" >/dev/null; then
        train_python -m src.tasks.event_vlm.rl sync-drive \
            --run-dir "$output" --remote-dir "$TENNIS_MEIJI_IA_DRIVE_OUTPUTS"
    fi
fi
train_python -m src.tasks.event_vlm.rl meiji-4451 verify \
    --output "$output" --mode "$mode" --cache "$hf_cache"

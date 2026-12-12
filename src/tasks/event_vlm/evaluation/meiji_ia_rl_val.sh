#!/usr/bin/env bash
# Fixed M2 val comparison for the meiji-ia LSF supervisor.
set -euo pipefail

: "${LSB_JOBID:?Run in an exclusive LSF GPU job}"
: "${TENNIS_MEIJI_IA_OUTPUT_DIR:?}"
: "${1:?Specify a1 or db-qa}"
: "${2:?Specify greedy or sampled}"
: "${3:?Specify the merged checkpoint}"
: "${4:?Specify its directory SHA-256}"
if (($# != 4)); then
  echo 'Usage: meiji_ia_rl_val.sh {a1|db-qa} {greedy|sampled} <checkpoint> <sha256>' >&2
  exit 2
fi

task=$1
mode=$2
checkpoint=$3
checkpoint_sha=$4
case "$mode" in
  greedy) sampling=(--n-samples 1 --temperature 0.0) ;;
  sampled) sampling=(--n-samples 8 --temperature 0.7 --top-p 0.8 --top-k 20 --seed 0) ;;
  *) echo "Unknown decoding mode: $mode" >&2; exit 2 ;;
esac

assets="/hpc_share/$USER/eval-3585"
val="$assets/data/val"
db_qa="$assets/inputs/mixed-3696"
pins=src/tasks/event_vlm/rl_readiness/val_manifest.json
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_USE_FLASHINFER_SAMPLER=0
common=(
  --cache "$assets/cache/hf" --checkpoint "$checkpoint"
  --expected-model-files-sha256 "$checkpoint_sha"
  --max-length 11920 --max-new-tokens 5120 --max-num-batched-tokens 32768
  --output "$TENNIS_MEIJI_IA_OUTPUT_DIR/$task-$mode" "${sampling[@]}"
)

case "$task" in
  a1)
    batch=16
    if [[ $mode == greedy ]]; then batch=32; fi
    exec "$assets/vllm-venv/bin/python" -u -m src.tasks.event_vlm.evaluation rl-val \
      --dataset "$val/event-vlm-sft-v1" --inputs "$val" \
      --sha256 "$(jq -er .a1_manifest_sha256 "$pins")" --batch-size "$batch" \
      "${common[@]}"
    ;;
  db-qa)
    batch=16
    if [[ $mode == greedy ]]; then batch=24; fi
    exec "$assets/vllm-venv/bin/python" -u -m src.tasks.event_vlm.db_qa eval-vllm \
      --model M2 --enable-thinking --legacy-val-bundle \
      --records "$db_qa/db_qa_dataset/val.jsonl" --records-sha256 "$(jq -er .db_qa_jsonl_sha256 "$pins")" \
      --bundle "$db_qa/db_qa_val_bundle" --bundle-sha256 "$(jq -er .db_qa_bundle_sha256 "$pins")" \
      --batch-size "$batch" "${common[@]}"
    ;;
  *) echo "Unknown val task: $task" >&2; exit 2 ;;
esac

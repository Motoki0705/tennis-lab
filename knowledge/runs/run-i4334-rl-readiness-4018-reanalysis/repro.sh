#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
  printf 'usage: %s LOCAL_WORK_DIRECTORY\n' "$0" >&2
  exit 2
fi
umask 077
work_dir=$1
mkdir -p "$work_dir/source"
archive=$(mktemp "$work_dir/4018-inputs.XXXXXX")
trap 'rm -f -- "$archive"' EXIT

ssh -o BatchMode=yes -o ConnectTimeout=10 meiji-ia 'bash -s' > "$archive" <<'REMOTE'
set -euo pipefail
cd "/hpc_share/$USER/eval-3585"
run_root=runs/m2-thinking-grpo-4018
files=(
  inputs/train/event-vlm-sft-v1/manifest.json
  inputs/train/event-vlm-sft-v1/train/examples.jsonl
  inputs/m2-mixed-3696-prepared/tool_call/manifest.json
  inputs/mixed-3696/db_qa_dataset/train_balanced.jsonl
  data/val/event-vlm-sft-v1/manifest.json
  data/val/event-vlm-sft-v1/val/examples.jsonl
)
for run in runA_sft_ep01 runB_untrained; do
  files+=("$run_root/$run/"{run.json,updates.jsonl})
  for round in "$run_root/$run"/rounds/round-*; do
    files+=("$round/"{plan.json,rollouts.jsonl})
  done
done
for run in a1_val_thinking_pass16/runA_ep01 a1_val_thinking_pass8/runA_ep01 a1_val_thinking_pass8/runB_ep01; do
  files+=("$run_root/eval-ep01-v2/$run/"{samples.jsonl,summary.json})
done
tar -cf - -- "${files[@]}" | gzip -1
REMOTE
tar -xzf "$archive" -C "$work_dir/source"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m scripts.analysis.event_vlm_rl_readiness reanalyze-4018 \
  --source-root "$work_dir/source" --output "$work_dir/report.json"

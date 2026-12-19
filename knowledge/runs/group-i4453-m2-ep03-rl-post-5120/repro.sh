#!/usr/bin/env bash
# Run from the repository root with a local copy of the meiji-ia val files.
set -euo pipefail

inputs=${1:?Specify the directory containing eval-3585 and rl-readiness-4335-40aac46b6279}
assets="$inputs/eval-3585"
runs="$inputs/rl-readiness-4335-40aac46b6279/runs"
sft="$assets/runs/20261207T102804Z-3696-eval/result-files"
runa="$assets/runs/m2-thinking-grpo-4018/eval-ep01-v2"
bundle=$(dirname "$0")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES=""

pins=src/tasks/event_vlm/rl_readiness/val_manifest.json
data=(--a1-dataset "$assets/data/val/event-vlm-sft-v1"
      --db-qa-jsonl "$assets/inputs/mixed-3696/db_qa_dataset/val.jsonl")
hashes=(--a1-sha256 "$(jq -er .a1_manifest_sha256 "$pins")"
        --db-qa-sha256 "$(jq -er .db_qa_jsonl_sha256 "$pins")")

jq -n --arg root "$runs" '
  def files($id): $root + "/" + $id + "/result-files/" + .key;
  {
    "a1-greedy":     ["20261212T115515Z-5c69", "20261219T090046Z-8e8a"],
    "a1-sampled":    ["20261212T120302Z-176f", "20261219T090842Z-9606"],
    "db-qa-greedy":  ["20261212T120032Z-bd48", "20261219T090458Z-9577"],
    "db-qa-sampled": ["20261212T120530Z-0cd2", "20261219T091001Z-a008"]
  } | with_entries(.value = {before: files(.value[0]), after: files(.value[1])})
' > "$tmp/runs.json"

pilot=(
  --manifest "$pins"
  --before "$runs/20261212T120803Z-e326/result-files"
  --after "$runs/20261219T091111Z-1718/result-files"
)
references=(
  --post-a1 "$(jq -er '."a1-greedy".after' "$tmp/runs.json")"
  --post-db "$(jq -er '."db-qa-greedy".after' "$tmp/runs.json")"
  --sft-a1-raw "$sft/a1_val/epoch-03/M2-tool_call/raw.jsonl"
  --sft-a1-metrics "$sft/a1_val/epoch-03/M2-tool_call/metrics.json"
  --sft-db "$sft/db_qa_val/mixed-epoch-03"
  --runa-a1 "$runa/a1_val_thinking_greedy/runA_ep01"
  --runa-a1-summary "$runa/a1_val_thinking_greedy/runA_ep01/summary.json"
  --runa-db "$runa/db_qa_val_thinking/runA_ep01"
  --runa-db-summary "$runa/db_qa_val_thinking/runA_ep01/summary.json"
)

reproduce_paired_analysis() {
  local script=$1
  local result=${script##*/}
  result=${result%.py}.json
  shift
  .venv/bin/python "$script" "${data[@]}" "$@" --output "$tmp/$result"
  cmp "$bundle/$result" "$tmp/$result"
  echo "$result matches"
}

reproduce_paired_analysis "$bundle/paired_val.py" "${hashes[@]}" --runs "$tmp/runs.json"
reproduce_paired_analysis "$bundle/paired_readiness.py" "${pilot[@]}"
reproduce_paired_analysis "$bundle/paired_vs_reference.py" "${hashes[@]}" "${references[@]}"

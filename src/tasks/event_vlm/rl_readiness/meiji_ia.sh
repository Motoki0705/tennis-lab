#!/usr/bin/env bash
# Workload for the meiji-ia LSF supervisor.
set -euo pipefail

: "${TENNIS_MEIJI_IA_ROOT:?}"
: "${TENNIS_MEIJI_IA_INPUT_DIR:?}"
: "${TENNIS_MEIJI_IA_OUTPUT_DIR:?}"
: "${TENNIS_MEIJI_IA_DRIVE_OUTPUTS:?}"

assets="/hpc_share/$USER/eval-3585"
val="$assets/data/val"
db_qa="$assets/inputs/mixed-3696"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_LOG_STATS_INTERVAL=1
export VLLM_USE_FLASHINFER_SAMPLER=0

if [[ ${1:-} == --restore ]]; then
  : "${2:?Specify the previous result-files directory or Drive URI}"
  rclone copy --checksum --no-traverse --exclude '*.lock' \
    "$2" "$TENNIS_MEIJI_IA_OUTPUT_DIR"
  shift 2
fi

# The two engines have different pinned Transformers and CUDA dependencies.
export RL_READINESS_VLLM_PYTHON="$assets/vllm-venv/bin/python"
export RL_READINESS_VLLM_PYTHONPATH="${PYTHONPATH:-}"
launcher=$(mktemp "$TENNIS_MEIJI_IA_INPUT_DIR/readiness-vllm.XXXXXXXX")
trap 'rm -f -- "$launcher"' EXIT
cat >"$launcher" <<'LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$RL_READINESS_VLLM_PYTHONPATH"
exec "$RL_READINESS_VLLM_PYTHON" "$@"
LAUNCHER
chmod 700 "$launcher"

PYTHONPATH="$assets/linear-kernel:$assets/overlay:${PYTHONPATH:-}" \
  "$TENNIS_MEIJI_IA_ROOT/venv/bin/python" -m src.tasks.event_vlm.rl_readiness run \
  --dataset "$val/event-vlm-sft-v1" --inputs "$val" \
  --db-qa-jsonl "$db_qa/db_qa_dataset/val.jsonl" --db-qa-bundle "$db_qa/db_qa_val_bundle" \
  --cache "$assets/cache/hf" --generation-python "$launcher" \
  --output "$TENNIS_MEIJI_IA_OUTPUT_DIR" --drive-output "$TENNIS_MEIJI_IA_DRIVE_OUTPUTS" \
  "$@"

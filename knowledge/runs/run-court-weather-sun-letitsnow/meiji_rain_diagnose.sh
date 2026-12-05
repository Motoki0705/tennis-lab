#!/usr/bin/env bash
# Replay steps 1–3 of the frozen 1,000-update rain schedule on A100.
set -euo pipefail
work=$(realpath -e "$1")
inputs=$(realpath -e "$2")
manifest_sha=$3
source_dir=$(realpath -e "$4")
fork_sha=$5
launcher=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
python="$work/vendor/letitsnow/venv/bin/python"
export HF_HOME="$work/cache/huggingface" HF_HUB_CACHE="$work/cache/huggingface/hub"
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DISABLE_PTX_JIT=1
test -s "$work/environment-ready.txt"
[[ $(git -C "$source_dir" rev-parse HEAD) == "$fork_sha" ]]
[[ -z $(git -C "$source_dir" status --porcelain --untracked-files=no) ]]
(
  cd "$inputs"
  printf '%s  transfer.sha256\n' "$manifest_sha" | sha256sum --check --status
  sha256sum --check --status transfer.sha256
)

output=${TENNIS_MEIJI_IA_OUTPUT_DIR:?Use the exclusive LSF GPU wrapper}
drive=${TENNIS_MEIJI_IA_DRIVE_OUTPUTS:?Declare the attempt output on Drive}
mkdir -p "$output"
checkpoint="$output/rain.pth"
trace="$output/sds-diagnostic.jsonl"
test ! -e "$trace"
test ! -e "$checkpoint"
nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader,nounits --loop-ms=500 > "$output/gpu-memory.csv" &
sampler=$!
stop_sampler() {
  kill "$sampler" 2>/dev/null || true
  wait "$sampler" 2>/dev/null || true
}
trap stop_sampler EXIT
set +e
timeout --signal=TERM --kill-after=30s 1200s "$python" -u "$source_dir/optimize.py" \
  --fixed-weather --config "$inputs/rain.json" --tracks "$inputs/mpm-rain" \
  --views "$inputs/sds-inputs/views.json" --embedding-cache "$inputs/rain-t5.pth" \
  --bg_path '' --seed 42 --stop-after 3 --checkpoint-interval 1 --trace-sds-step 3 \
  --offload model --cfg-execution batch --vae-checkpoint --vae-slicing --host-activations \
  --checkpoint "$checkpoint" 2>&1 | tee "$trace"
codes=("${PIPESTATUS[@]}")
set -e
stop_sampler
trap - EXIT
(( codes[1] == 0 ))
summary_code=0
"$python" "$launcher/summarize_rain_sds.py" "$trace" "$launcher/rain-prefix.json" \
  "${codes[0]}" "$output/diagnosis.json" || summary_code=$?
(
  cd "$output"
  files=(sds-diagnostic.jsonl gpu-memory.csv)
  if [[ -s diagnosis.json ]]; then files+=(diagnosis.json); fi
  if [[ -s rain.pth ]]; then files+=(rain.pth); fi
  sha256sum "${files[@]}" > result.sha256
)
rclone copy --checksum --no-traverse "$output" "$drive"
exit "$summary_code"

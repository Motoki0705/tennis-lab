#!/usr/bin/env bash
# Run one absolute interval of the fixed production SDS schedule.
set -euo pipefail
work=$(realpath -e "$1")
inputs=$(realpath -e "$2")
manifest_sha=$3
effect=$4
begin=$5
end=$6
previous=$7
amp_fork=${8:-}
[[ "$manifest_sha" =~ ^[a-f0-9]{64}$ ]]
[[ "$begin" =~ ^(0|[1-9][0-9]{0,2})$ && "$end" =~ ^([1-9][0-9]{0,2}|1000)$ ]]
(( begin < end ))
case "$effect" in rain|fog) ;; *) exit 2 ;; esac
launcher=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
source_dir="$work/vendor/letitsnow/source"
fork=121dd332e68f4f4a9e4506edcc2a42bcf09df194
progress=()
checkpoint_interval=25
result_files=("$effect.pth" sds-updates.jsonl gpu-memory.csv)
if [[ -n "$amp_fork" ]]; then
  [[ "$effect" == rain && "$amp_fork" =~ ^[a-f0-9]{40}$ && "$begin" -ge 2 ]]
  source_dir="$work/vendor/letitsnow/amp-${amp_fork:0:12}"
  fork=$amp_fork
  checkpoint_interval=1
  progress=(--amp-backoff)
  result_files+=(sds-amp.json)
fi
python="$work/vendor/letitsnow/venv/bin/python"
export HF_HOME="$work/cache/huggingface" HF_HUB_CACHE="$work/cache/huggingface/hub"
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DISABLE_PTX_JIT=1
test -s "$work/environment-ready.txt"
[[ $(git -C "$source_dir" rev-parse HEAD) == "$fork" ]]
(
  cd "$inputs"
  printf '%s  transfer.sha256\n' "$manifest_sha" | sha256sum --check --status
  sha256sum --check --status transfer.sha256
)

output=${TENNIS_MEIJI_IA_OUTPUT_DIR:?Use the exclusive LSF GPU wrapper}
drive=${TENNIS_MEIJI_IA_DRIVE_OUTPUTS:?Declare the attempt output on Drive}
mkdir -p "$output"
checkpoint="$output/$effect.pth"
test ! -e "$checkpoint"
resume=()
if (( begin )); then
  [[ "$previous" =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}$ ]]
  predecessor="$(dirname "$(dirname "$output")")/$previous"
  (
    cd "$predecessor/result-files"
    sha256sum --check --status result.sha256
  )
  if [[ -n "$amp_fork" && "$begin" == 2 ]]; then
    [[ "$previous" == 20261205T003059Z-7811 ]]
    printf '%s  %s\n' 4b660904e510550b04321745e82e1d653e6042b317cfc66ebb2dba7ff677c394 \
      "$predecessor/result-files/rain.pth" | sha256sum --check --strict --status
  fi
  "$python" - "$predecessor" "$effect" "$begin" <<'PY'
import json
import sys
from pathlib import Path
import torch

root = Path(sys.argv[1])
effect, step = sys.argv[2], int(sys.argv[3])
status = json.loads((root / "record/status.json").read_text())
if status["state"] != "completed" or status["exit_code"] != 0 or not status["outputs"]["last_saved_at"]:
    raise SystemExit("The preceding production SDS segment did not finish and publish")
ckpt = torch.load(root / "result-files" / f"{effect}.pth", map_location="cpu", weights_only=True)
if (ckpt["step"], ckpt["plan"]["effect"], ckpt["plan"]["clip_start"]) != (step, effect, None):
    raise SystemExit("The preceding checkpoint differs from the production SDS interval")
PY
  cp --reflink=auto "$predecessor/result-files/$effect.pth" "$checkpoint"
  resume=(--resume)
else
  [[ "$previous" == initial ]]
fi

nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader,nounits --loop-ms=500 > "$output/gpu-memory.csv" &
sampler=$!
stop_sampler() {
  kill "$sampler" 2>/dev/null || true
  wait "$sampler" 2>/dev/null || true
}
trap stop_sampler EXIT
timeout --signal=TERM --kill-after=30s 3300s "$python" -u "$source_dir/optimize.py" \
  --fixed-weather --config "$inputs/$effect.json" --tracks "$inputs/mpm-$effect" \
  --views "$inputs/sds-inputs/views.json" --embedding-cache "$inputs/$effect-t5.pth" \
  --bg_path '' --seed 42 --stop-after "$end" --checkpoint-interval "$checkpoint_interval" \
  --offload model --cfg-execution batch --vae-checkpoint --vae-slicing --host-activations \
  --checkpoint "$checkpoint" "${resume[@]}" 2>&1 \
  | "$python" -u "$launcher/meiji_sds_progress.py" "$checkpoint" "$begin" "$end" "$drive" "${progress[@]}"
stop_sampler
trap - EXIT
(
  cd "$output"
  test -s gpu-memory.csv
  sha256sum "${result_files[@]}" > result.sha256
)
rclone copy --checksum --no-traverse "$output" "$drive"

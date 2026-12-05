#!/usr/bin/env bash
set -euo pipefail
inputs=$(realpath -e "$1")
scene=$(realpath -e "$2")
level=$3
root=$(realpath -e outputs/court_detection/campaign/weather-sun-ablation-v1)
prod="$root/w2-production"
vendor="$root/vendor/letitsnow"
run="$PWD/knowledge/runs/run-court-weather-sun-letitsnow"
python="$PWD/.venv/bin/python"
output="$prod/fog-train-20261205T001103Z-6e86"
export PYTHONPATH="$run:$PWD/knowledge/runs/run-court-weather-sun-weatheredit:$PWD/knowledge/runs/run-court-weather-sun-generation:$PWD"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[[ $(git -C "$vendor/source" rev-parse HEAD) == ecc27a60cd724fd6f38284cbfd9483dcd72ab5c0 ]]
command=("$python" -B "$run/fog_training.py" --inputs "$inputs" --production "$prod"
         --vendor-python "$vendor/venv/bin/python" --vendor-source "$vendor/source"
         --strength-scene-root "$scene" --output "$output" --level "$level")
if [[ ${4:-} == --preflight ]]; then
  exec env CUDA_VISIBLE_DEVICES='' "${command[@]}" --preflight
fi

queue=${TRAINING_QUEUE_DIR:?Use the shared queue for MPM and rendering}
mpm_job=$4
[[ "$mpm_job" =~ ^[0-9A-Za-z_.-]+_i2710-w2-train-fog-${level}-mpm\.job$ ]]
test -f "$queue/done/$mpm_job"
tracks="$prod/episodes/train-fog-$level/manifest.json"
digest=$(awk -v path="$tracks" '$2 == path { print $1 }' "$queue/logs/${mpm_job%.job}.log")
[[ "$digest" =~ ^[a-f0-9]{64}$ ]]
report="$output/$level.${TENNIS_RUN_ID:?Use the shared queue}.gpu.jsonl"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
exec systemd-run --user --scope --collect --quiet -p MemoryMax=10G -p MemorySwapMax=0 -- \
  "$python" -B "$run/gpu_guard.py" --report "$report" --seconds 3300 -- \
  "${command[@]}" --track-sha "$digest"

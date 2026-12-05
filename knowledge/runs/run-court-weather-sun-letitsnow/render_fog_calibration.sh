#!/usr/bin/env bash
# Run the assigned fog views only after the completed A100 result is verified.
set -euo pipefail
run="$PWD/knowledge/runs/run-court-weather-sun-letitsnow"
generation="$PWD/knowledge/runs/run-court-weather-sun-generation"
campaign=outputs/court_detection/campaign/weather-sun-ablation-v1
root=$(realpath -e "$campaign")
prod="$root/w2-production"
assets=$(realpath -e "$1")
inputs=$(realpath -e "$2")
anchors=$(realpath -e "$3")
scene=$(realpath -e "$4")
result_name=$(basename "$assets")
[[ "$result_name" =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}$ ]]
preflight="$prod/calibration-preflight"
source_dir="$root/vendor/letitsnow/source"
python="$PWD/.venv/bin/python"
export PYTHONPATH="$run:$PWD/knowledge/runs/run-court-weather-sun-weatheredit:$generation:$PWD"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

jq -e --arg run "$result_name" '
  .run_id == $run and .state == "completed" and .exit_code == 0 and
  (.outputs.last_saved_at | type == "string" and length > 0)
' "$assets/status.json" >/dev/null
(cd "$assets" && sha256sum --check --strict --status result.sha256)
sha=$(awk '$2 == "fog.pth" {print $1}' "$assets/result.sha256")
[[ "$sha" =~ ^[a-f0-9]{64}$ ]]
printf '%s  %s\n' \
  a253af5aff4927cc5dabdca095149e8bf7662e4d3136222637333ac89504494b "$inputs/view-manifest.json" \
  b16ac69a66db63d2f4bcddfa5e180edfb5d6585263e3a56468bb8644a66e8984 "$anchors" \
  2d915cfcbc70a7b2054d450d2ce3b4b3ed19f0922536efbe8b2467bcaaba9505 "$preflight/settings.json" \
  bf5b50857f144fd7e49ed3a7370dd1caf4258b5b88779e59fd0b09ac56aa251d "$preflight/no-edit-qa.json" \
  | sha256sum --check --status
[[ $(git -C "$source_dir" rev-parse HEAD) == ecc27a60cd724fd6f38284cbfd9483dcd72ab5c0 ]]

out="$prod/fog-calibration-$result_name"
mkdir "$out"
"$python" -B "$run/fog_calibration.py" pin --checkpoint "$assets/fog.pth" --sha256 "$sha" \
  --config "$source_dir/configs/fog.json" --production "$prod" --output "$out/checkpoints.json"
systemd-run --user --scope --collect --quiet -p MemoryMax=10G -p MemorySwapMax=0 -- \
  "$python" -B "$run/gpu_guard.py" --report "$out/gpu.jsonl" --seconds 3300 -- \
  "$python" -B "$run/shard_adapter.py" --inputs "$inputs" \
  --vendor-python "$root/vendor/letitsnow/venv/bin/python" --vendor-source "$source_dir" \
  --settings "$preflight/settings.json" --checkpoint "$out/checkpoints.json" \
  --calibration-effect fog --output "$out/edited" --retain-layers "$out/layers" \
  --strength-scene-root "$scene"
"$python" -B "$run/fog_calibration.py" report --inputs "$inputs" --anchors "$anchors" \
  --preflight "$preflight" --checkpoints "$out/checkpoints.json" \
  --edited "$out/edited" --output "$out/fog-qa.json"
(cd "$out" && sha256sum fog-qa.json edited.strength.json edited.json layers/result.json gpu.jsonl > result.sha256)
cat "$out/result.sha256"

#!/usr/bin/env bash
set -euo pipefail
stage=$1
shift
run=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
root=$(realpath -e outputs/court_detection/campaign/weather-sun-ablation-v1)
prod="$root/w2-production"
source_dir="$root/vendor/letitsnow/source"
python="$root/vendor/letitsnow/venv/bin/python"
guard="$PWD/.venv/bin/python"
plan_sha=$1
shift
[[ "$plan_sha" =~ ^[a-f0-9]{64}$ ]]
printf '%s  %s\n' "$plan_sha" "$prod/plan.json" | sha256sum --check --status
fork=$(jq -er '.repositories[0].local_static_fit_commit' "$run/vendor.json")
[[ $(git -C "$source_dir" rev-parse HEAD) == "$fork" ]]
fit="$prod/static-3dgs"

case "$stage" in
  static)
    end=$1
    [[ "$end" =~ ^(5000|10000|15000|20000|25000|30000)$ ]]
    begin=$((end - 5000))
    model="$fit/weather-static.pth"
    command=("$python" "$run/torch_entry.py" "$source_dir/train.py"
             --source_path "$root/w2-b00-input-check" --model_path "$fit"
             --data_device cpu --resolution 1 --distill_feature_dim 0 --iterations 30000
             --test_iterations 0 --save_iterations 30000 --weather-segment-end "$end")
    if (( begin > 0 )); then
      if [[ ${W2_PREFLIGHT:-0} != 1 || -f "$fit/step-$begin.sha256" ]]; then
        (cd "$fit" && sha256sum --check --status "step-$begin.sha256")
      fi
      command+=(--start_checkpoint "$model")
      if [[ ${W2_PREFLIGHT:-0} == 1 && -f "$fit/step-$begin.sha256" ]]; then
        exec env CUDA_VISIBLE_DEVICES='' "${command[0]}" -B "${command[@]:2}" \
          --validate-weather-resume
      fi
    else
      [[ ! -e "$model" ]]
    fi
    label="static-$end"
    ;;
  rain|fog)
    mesh=${W2_B00_SHARED_PROXY:?Set the pinned shared PLY}
    effect=$stage
    episode=${1:-}
    if [[ ${W2_PREFLIGHT:-0} != 1 ]]; then
      (cd "$fit" && sha256sum --check --status points.sha256)
    fi
    config="$source_dir/configs/$effect.json"
    points="$fit/point_cloud/iteration_30000/point_cloud.ply"
    "$guard" - "$prod/plan.json" "$prod/domain.json" "$config" "$mesh" "$effect" <<'PY'
import hashlib
import json
import sys

def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

with open(sys.argv[1]) as stream:
    plan = json.load(stream)
domain, config, mesh, effect = sys.argv[2:]
if [digest(domain), digest(config), digest(mesh)] != [
    plan['domain_sha256'], plan['config_sha256'][effect], plan['proxy_mesh_sha256']
]:
    raise SystemExit('MPM inputs failed the frozen SHA-256 checks')
PY
    export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    tracks="$prod/mpm-$effect"
    seed=42
    label="mpm-$effect"
    if [[ -n "$episode" ]]; then
      [[ "$episode" =~ ^(calibration|train|stress)-${effect}-(weak|medium)$ ]]
      role=${episode%%-*}
      views=${W2_B00_VIEW_MANIFEST:?Set the frozen view manifest}
      views_sha=$(jq -er '.view_manifest_sha256' "$prod/plan.json")
      printf '%s  %s\n' "$views_sha" "$views" | sha256sum --check --status
      seed=$(jq -er --arg role "$role" --arg clip "$episode" --arg effect "$effect" '
        [.samples[$role][] | .edit.weather? | select(.clip_id == $clip)] as $rows
        | if any($rows[]; .kind != $effect) then error("W2 effect changed") else
            ($rows | map(.particle_seed) | unique
             | if length == 1 then .[0] else error("Expected a single frozen seed") end)
          end
      ' "$views")
      [[ "$seed" =~ ^[0-9]{1,10}$ ]]
      (( seed < 4294967296 ))
      tracks="$prod/episodes/$episode"
      label="mpm-$episode"
    fi
    command=("$python" -u "$source_dir/simulate.py" --fixed-weather
             --config "$config" --domain "$prod/domain.json" --mesh-path "$mesh"
             --points "$points" --output-dir "$tracks" --seed "$seed" --device-memory-GB 4.0)
    ;;
  *) printf 'Unknown production stage %s\n' "$stage" >&2; exit 2 ;;
esac

if [[ ${W2_PREFLIGHT:-0} == 1 ]]; then
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi

export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
systemd-run --user --scope --collect --quiet -p MemoryMax=10G -p MemorySwapMax=0 -- \
  "$guard" "$run/gpu_guard.py" --seconds 3480 --rss-limit-gib 8 --memory-max-gib 10 \
  --report "$prod/$label.${TENNIS_RUN_ID:?Run through the shared GPU queue}.jsonl" -- "${command[@]}"

if [[ "$stage" == static ]]; then
  (
    cd "$fit"
    sha256sum weather-static.pth > "step-$end.sha256.partial"
    mv "step-$end.sha256.partial" "step-$end.sha256"
    if (( end == 30000 )); then
      sha256sum point_cloud/iteration_30000/point_cloud.ply > points.sha256.partial
      mv points.sha256.partial points.sha256
    fi
  )
else
  sha256sum "$tracks/manifest.json"
fi

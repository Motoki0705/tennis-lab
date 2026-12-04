#!/usr/bin/env bash
# One stage per exclusive training queue job. Run from the repository root.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
stage=$1
root=${2:-outputs/court_detection/campaign/weather-sun-ablation-v1}
run_dir=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
root=$(realpath -e "$root")
fixture="$root/w2-smoke-fixture"
results="$root/w2-smoke-results"
letitsnow="$root/vendor/letitsnow"
adapter_python="$PWD/.venv/bin/python"
rss_limit=8
memory_max=10
seconds=${W2_SMOKE_SECONDS:-840}
stripe_rows=${W2_VAE_STRIPE_ROWS:-0}
layout=()
if [[ ${W2_VAE_CUDNN_LAYOUT:-0} == 1 ]]; then layout=(--vae-cudnn-layout); fi
if [[ ! "$seconds" =~ ^[0-9]+$ ]] || (( seconds < 1 || seconds > 840 )); then
  printf 'Expected a smoke deadline from 1 to 840 seconds\n' >&2
  exit 2
fi

case "$stage" in
  static-3dgs|static-2dgs)
    method=letitsnow
    if [[ "$stage" == static-2dgs ]]; then method=2dgs; fi
    command=("$root/vendor/$method/venv/bin/python" "$run_dir/torch_entry.py"
             "$run_dir/static_smoke.py" "$method")
    ;;
  mpm-rain|mpm-fog|b00-mpm-rain|b00-mpm-fog)
    effect=${stage##*-}
    vendor_python=${W2_MPM_PYTHON:-$letitsnow/venv/bin/python}
    inputs="$fixture"
    tracks="$results/$stage"
    if [[ "$stage" == b00-mpm-* ]]; then
      inputs=${W2_B00_SMOKE_INPUT:?Set the pinned B00 diagnostic directory}
      tracks="$inputs/mpm-$effect"
    fi
    if [[ -f /usr/lib/wsl/lib/libcuda.so ]]; then
      export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    command=("$vendor_python" -u "$letitsnow/source/simulate.py" --fixed-weather
             --config "$inputs/$effect.json" --domain "$inputs/domain.json"
             --points "$inputs/points.ply" --mesh-path "$inputs/mesh.ply"
             --output-dir "$tracks" --seed 42
             --device-memory-GB "${W2_MPM_DEVICE_MEMORY_GB:-4.0}")
    if [[ ${W2_MPM_RESUME:-0} == 1 ]]; then command+=(--resume); fi
    ;;
  sds-small-rain|sds-small-fog|sds-stripe-parity-rain|sds-stripe-parity-fog|sds-layout-parity-rain|sds-layout-parity-fog|sds-repeatability-rain|sds-repeatability-fog)
    rss_limit=18
    memory_max=18
    effect=${stage##*-}
    updates=3
    if [[ "$stage" == sds-repeatability-* ]]; then updates=1; fi
    command=("$letitsnow/venv/bin/python" "$run_dir/torch_entry.py" "$letitsnow/source/optimize.py"
             --fixed-weather --config "$fixture/$effect.json" --bg_path ""
             --tracks "$results/mpm-$effect" --views "$fixture/views-352x240.json"
             --checkpoint "$results/$stage.pth" --embedding-cache "$results/$effect-t5.pth"
             --small-fixture --clip-start 10 --stop-after "$updates" --checkpoint-interval 1
             --offload model --cfg-execution batch --vae-checkpoint --vae-slicing)
    if [[ "$stage" == sds-stripe-parity-* ]]; then
      command+=(--compare-vae-stripes --vae-stripe-rows "$stripe_rows" --host-activations)
    elif [[ "$stage" == sds-layout-parity-* ]]; then
      command+=(--compare-vae-memory --vae-cudnn-layout --host-activations)
    elif [[ "$stage" == sds-repeatability-* ]]; then
      output="$results/$stage.${TENNIS_RUN_ID:-preflight}"
      command=(bash "$run_dir/repeat_sds.sh" "$output" "${command[@]}" --host-activations)
      if [[ ${W2_PREFLIGHT:-0} == 1 ]]; then exec "${command[@]}"; fi
    fi
    ;;
  sds-full-rain|sds-full-fog)
    rss_limit=18
    memory_max=18
    effect=${stage#sds-full-}
    full_inputs=${W2_B00_SMOKE_INPUT:?Set the pinned B00 tracks and views directory}
    clip=${W2_B00_LATE_TICK:?Set the measured representative late start tick}
    if [[ "$clip" != 250 ]]; then printf 'Expected the registered late B00 tick\n' >&2; exit 2; fi
    receipt_sha=${W2_B00_CAPTURE_RECEIPT_SHA:?Set the receipt SHA emitted by the NHT cache job}
    export PYTHONPATH="$letitsnow/source:$PWD"
    export HF_HUB_OFFLINE=1
    if [[ ${W2_PREFLIGHT:-0} == 1 ]]; then
      "$letitsnow/venv/bin/python" "$run_dir/verify_sds_inputs.py" "$full_inputs" "$receipt_sha" \
        --preflight "$effect" "$clip" "$results"
    fi
    "$adapter_python" "$run_dir/verify_sds_inputs.py" "$full_inputs" "$receipt_sha"
    checkpoint="$results/$stage.pth"
    if [[ "$stripe_rows" != 0 ]]; then checkpoint="$results/$stage-stripes-$stripe_rows.pth"; fi
    if (( ${#layout[@]} )); then checkpoint="$results/$stage-cudnn-layout.pth"; fi
    command=("$letitsnow/venv/bin/python" "$run_dir/torch_entry.py" "$letitsnow/source/optimize.py"
             --fixed-weather --config "$full_inputs/$effect.json" --bg_path ""
             --tracks "$full_inputs/mpm-$effect" --views "$full_inputs/sds-inputs/views.json"
             --checkpoint "$checkpoint" --embedding-cache "$results/$effect-t5.pth"
             --clip-start "$clip" --stop-after 3 --checkpoint-interval 1
             --offload "${W2_SDS_OFFLOAD:-model}" --cfg-execution batch
             --vae-checkpoint --vae-slicing --host-activations --vae-stripe-rows "$stripe_rows"
             "${layout[@]}")
    ;;
  b00-3dgs-100|b00-2dgs-100)
    inputs=${W2_B00_STATIC_INPUT:?Set the pinned train-only B00 COLMAP directory}
    method=letitsnow
    optional=(--distill_feature_dim 0)
    if [[ "$stage" == b00-2dgs-100 ]]; then method=2dgs; optional=(--port 0); fi
    command=("$root/vendor/$method/venv/bin/python" "$run_dir/torch_entry.py"
             "$root/vendor/$method/source/train.py" --source_path "$inputs"
             --model_path "$results/$stage" --data_device cpu --resolution 1
             --iterations 100 --test_iterations 0 --save_iterations 100 --checkpoint_iterations 100
             "${optional[@]}")
    ;;
  b00-tsdf-common)
    inputs=${W2_B00_STATIC_INPUT:?Set the pinned train-only B00 COLMAP directory}
    plan=${W2_B00_TSDF_PLAN:?Set the registered common-box TSDF plan}
    command=("$root/vendor/2dgs/venv/bin/python" "$run_dir/torch_entry.py"
             "$root/vendor/2dgs/source/render.py" --source_path "$inputs"
             --model_path "$results/b00-2dgs-100" --iteration 100 --data_device cpu
             --skip_train --skip_test --stream_tsdf --tsdf_plan "$plan"
             --mesh_output "$results/$stage")
    ;;
  b00-nht-probe|b00-nht-cost|b00-nht-full)
    if [[ "$stage" == b00-nht-full ]]; then
      mesh=${W2_B00_SHARED_PROXY:?Set the approved W1/W2 proxy mesh}
    else
      inputs=${W2_B00_SMOKE_INPUT:?Set the pinned B00 diagnostic directory}
      mesh="$inputs/mesh.ply"
    fi
    export PYTHONPATH="$run_dir:$PWD/knowledge/runs/run-court-weather-sun-weatheredit:$PWD/knowledge/runs/run-court-weather-sun-generation:$PWD${PYTHONPATH:+:$PYTHONPATH}"
    command=("$adapter_python" -u "$run_dir/prepare_sds_views.py"
             --scene-export "${W2_B00_SCENE_EXPORT:?Set the pinned scene export}"
             --nht-scene "${W2_B00_NHT_SCENE:?Set the pinned NHT scene}"
             --nht-executable "${W2_NHT_RENDER:?Set the public NHT command}"
             --mesh "$mesh" --mesh-sha256 "${W2_B00_MESH_SHA:?Set the mesh SHA}"
             --vendor-python "$root/vendor/2dgs/venv/bin/python" --near 0.01 --far 10000000000)
    if [[ "$stage" == b00-nht-probe ]]; then
      command+=(--output "$inputs/sds-inputs" --smoke-views 4
                --qa-views "${W2_B00_QA_VIEWS:?Set the frozen view manifest directory}"
                --qa-anchors "${W2_B00_QA_ANCHORS:?Set the frozen QA anchors}")
    elif [[ "$stage" == b00-nht-cost ]]; then
      command+=(--output "$results/b00-nht-cost" --smoke-views 48)
    else
      command+=(--output "$root/w2-production/sds-inputs"
                --reuse-rgb-cache "$results/b00-nht-cost"
                --reuse-rgb-receipt-sha256 c7dca97cf0212a7f7971880d5e97cb2c3a4a75d12746e91dcf5e19183b7e17dd)
    fi
    if [[ ${W2_PREFLIGHT:-0} == 1 ]]; then
      exec "${command[@]}" --validate-only
    fi
    ;;
  *) printf 'Unknown smoke stage %s\n' "$stage" >&2; exit 2 ;;
esac
if [[ "$stage" == sds-* && ${W2_PREFLIGHT:-0} == 1 ]]; then
  exec env CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 "${command[0]}" "${command[@]:2}" --validate-only
fi
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
exec systemd-run --user --scope --collect --quiet \
  -p "MemoryMax=${memory_max}G" -p MemorySwapMax=0 -- \
  "$adapter_python" "$run_dir/gpu_guard.py" --seconds "$seconds" \
  --rss-limit-gib "$rss_limit" --memory-max-gib "$memory_max" \
  --report "$results/$stage.${TENNIS_RUN_ID:?queue job ID required}.jsonl" -- "${command[@]}"

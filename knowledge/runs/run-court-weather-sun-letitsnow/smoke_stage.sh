#!/usr/bin/env bash
# One stage per exclusive training queue job. Run from the repository root.
set -euo pipefail
stage=$1
root=${2:-outputs/court_detection/campaign/weather-sun-ablation-v1}
run_dir=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
root=$(realpath -e "$root")
fixture="$root/w2-smoke-fixture"
results="$root/w2-smoke-results"
letitsnow="$root/vendor/letitsnow"
adapter_python="$PWD/.venv/bin/python"

case "$stage" in
  static-3dgs|static-2dgs)
    method=letitsnow
    if [[ "$stage" == static-2dgs ]]; then method=2dgs; fi
    command=("$root/vendor/$method/venv/bin/python" "$run_dir/torch_entry.py"
             "$run_dir/static_smoke.py" "$method")
    ;;
  mpm-rain|mpm-fog)
    effect=${stage#mpm-}
    vendor_python=${W2_MPM_PYTHON:-$letitsnow/venv/bin/python}
    if [[ -f /usr/lib/wsl/lib/libcuda.so ]]; then
      export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    command=("$vendor_python" -u "$letitsnow/source/simulate.py" --fixed-weather
             --config "$fixture/$effect.json" --domain "$fixture/domain.json"
             --points "$fixture/points.ply" --mesh-path "$fixture/mesh.ply"
             --output-dir "$results/$stage" --seed 42
             --device-memory-GB "${W2_MPM_DEVICE_MEMORY_GB:-4.0}")
    if [[ ${W2_MPM_RESUME:-0} == 1 ]]; then command+=(--resume); fi
    ;;
  sds-small-rain|sds-small-fog)
    effect=${stage#sds-small-}
    command=("$letitsnow/venv/bin/python" "$run_dir/torch_entry.py" "$letitsnow/source/optimize.py"
             --fixed-weather --config "$fixture/$effect.json" --bg_path ""
             --tracks "$results/mpm-$effect" --views "$fixture/views-352x240.json"
             --checkpoint "$results/$stage.pth" --embedding-cache "$results/$effect-t5.pth"
             --small-fixture --clip-start 10 --stop-after 3 --checkpoint-interval 1
             --offload model --compare-cfg --vae-checkpoint --vae-slicing)
    ;;
  sds-full-rain|sds-full-fog)
    effect=${stage#sds-full-}
    full_inputs=${W2_B00_SMOKE_INPUT:?Set the pinned B00 tracks and views directory}
    clip=${W2_B00_LATE_TICK:?Set the measured representative late start tick}
    if (( clip < 250 )); then printf 'Expected a late B00 tick\n' >&2; exit 2; fi
    command=("$letitsnow/venv/bin/python" "$run_dir/torch_entry.py" "$letitsnow/source/optimize.py"
             --fixed-weather --config "$full_inputs/$effect.json" --bg_path ""
             --tracks "$full_inputs/mpm-$effect" --views "$full_inputs/views.json"
             --checkpoint "$results/$stage.pth" --embedding-cache "$results/$effect-t5.pth"
             --clip-start "$clip" --stop-after 3 --checkpoint-interval 1
             --offload model --vae-checkpoint --vae-slicing)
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
  b00-tsdf-100)
    inputs=${W2_B00_STATIC_INPUT:?Set the pinned train-only B00 COLMAP directory}
    depth=${W2_B00_TSDF_DEPTH_TRUNC:?Set the diagnostic truncation in scene units}
    command=("$root/vendor/2dgs/venv/bin/python" "$run_dir/torch_entry.py"
             "$root/vendor/2dgs/source/render.py" --source_path "$inputs"
             --model_path "$results/b00-2dgs-100" --iteration 100 --data_device cpu
             --skip_train --skip_test --stream_tsdf --voxel_size 0.004 --sdf_trunc 0.02
             --depth_trunc "$depth")
    ;;
  *) printf 'Unknown smoke stage %s\n' "$stage" >&2; exit 2 ;;
esac
exec "$adapter_python" "$run_dir/gpu_guard.py" --seconds 840 \
  --report "$results/$stage.${TENNIS_RUN_ID:?queue job ID required}.jsonl" -- "${command[@]}"

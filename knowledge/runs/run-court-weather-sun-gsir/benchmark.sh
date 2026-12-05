#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 8 || $# -gt 9 || -z "${TENNIS_RUN_ID:-}" ]]; then
    printf 'Run through the training queue: benchmark.sh PHASE CAMPAIGN PIN RECEIVERS ATTEMPT PARENT_GEOMETRY SCENE_SHA256 LIGHTING_SHA256 [PARENT_PIN]\n' >&2
    exit 2
fi
phase=$1
campaign=$2
pin=$3
receivers=$4
attempt=$5
young=$6
scene_sha256=$7
lighting_sha256=$8
vendor="$campaign/vendor/gsir"
run=$(dirname -- "$0")
python=.venv/bin/python

run_stage() {
    local name=$1 stage=$2 output=$3
    shift 3
    local stage_dir="$attempt/$name"
    local request="$stage_dir/request.json"
    local request_sha256
    "$python" -B "$run/make_request.py" stage \
        --mode benchmark --stage "$stage" --campaign "$campaign" \
        --scene-sha256 "$scene_sha256" --lighting-sha256 "$lighting_sha256" \
        --pin "$pin" --request "$request" --output "$output" "$@"
    request_sha256=$(sha256sum "$request" | cut -d' ' -f1)
    "$python" -B "$run/run_gsir.py" \
        --vendor "$vendor" --pin "$pin" --request "$request" \
        --request-sha256 "$request_sha256" \
        --metrics "$stage_dir/metrics.jsonl" --receipt "$stage_dir/receipt.json"
}

half="$attempt/geometry-1000/geometry.pt"
geometry="$attempt/geometry-2000/geometry.pt"

case "$phase" in
    geometry)
        run_stage geometry-1000 geometry "$half" --stop-after-step 1000
        run_stage geometry-2000 geometry "$geometry" --resume "$half"
        run_stage shadow-young shadow_probe "$attempt/shadow-young/probe.json" \
            --geometry "$young" --shadow-receivers "$receivers"
        run_stage shadow-mature shadow_probe "$attempt/shadow-mature/probe.json" \
            --geometry "$geometry" --shadow-receivers "$receivers"
        ;;
    appearance)
        test -s "$attempt/shadow-mature/receipt.json"
        chunk="$attempt/bake-coarse/chunk.pt"
        volume="$attempt/bake-join/volume.pt"
        material="$attempt/material/material.pt"
        run_stage bake-native-young bake_probe "$attempt/bake-native-young/chunks" --geometry "$young" --limit 128
        run_stage bake-native-mature bake_probe "$attempt/bake-native-mature/chunks" --geometry "$geometry" --limit 128
        # Complete small AO volume for the material timing only.
        run_stage bake-coarse bake "$chunk" --geometry "$geometry" --limit 64
        run_stage bake-join bake_join "$volume" --geometry "$geometry" --chunks "$chunk"
        run_stage material material "$material" --geometry "$geometry" --bake "$volume"
        run_stage edit-render relight "$attempt/edit-render/images" \
            --material "$material" --bake "$volume" --shadow-receivers "$receivers" --edited-timing
        run_stage control-render relight "$attempt/control-render/images" \
            --material "$material" --bake "$volume" --shadow-receivers "$receivers"
        ;;
    box-first)
        prior_dir=$(dirname -- "$young")
        test -s "$prior_dir/receipt.json"
        run_stage geometry-4500 geometry "$attempt/geometry-4500/geometry.pt" \
            --benchmark-geometry-limit 7000 --stop-after-step 4500 --resume "$young" \
            --extend-from-request "$prior_dir/request.json" --extend-from-pin "${9:?Set the original 2000-step runtime pin}"
        run_stage shadow-box-2000 shadow_probe "$attempt/shadow-box-2000/probe.json" \
            --geometry "$young" --shadow-receivers "$receivers"
        ;;
    box-second)
        test -s "$attempt/geometry-4500/receipt.json"
        test -s "$attempt/shadow-box-2000/receipt.json"
        mature="$attempt/geometry-7000/geometry.pt"
        run_stage geometry-7000 geometry "$mature" \
            --benchmark-geometry-limit 7000 --resume "$attempt/geometry-4500/geometry.pt"
        run_stage shadow-box-7000 shadow_probe "$attempt/shadow-box-7000/probe.json" \
            --benchmark-geometry-limit 7000 --geometry "$mature" --shadow-receivers "$receivers"
        ;;
    box-checkpoints)
        test -s "$attempt/geometry-4500/receipt.json"
        test -s "$attempt/geometry-7000/receipt.json"
        run_stage shadow-box-4500 shadow_probe "$attempt/shadow-box-4500/probe.json" \
            --benchmark-geometry-limit 7000 --geometry "$attempt/geometry-4500/geometry.pt" \
            --shadow-receivers "$receivers"
        run_stage shadow-post-7000 shadow_probe "$attempt/shadow-post-7000/probe.json" \
            --benchmark-geometry-limit 7000 --geometry "$attempt/geometry-7000/geometry.pt" \
            --shadow-receivers "$receivers"
        run_stage shadow-post-2000 shadow_probe "$attempt/shadow-post-2000/probe.json" \
            --geometry "$young" --shadow-receivers "$receivers"
        run_stage bake-native-7000 bake_probe "$attempt/bake-native-7000/chunks" \
            --benchmark-geometry-limit 7000 --geometry "$attempt/geometry-7000/geometry.pt" --limit 128
        ;;
    *)
        printf 'Unknown benchmark phase: %s\n' "$phase" >&2
        exit 2
        ;;
esac

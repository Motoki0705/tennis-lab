#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 5 || -z "${TENNIS_RUN_ID:-}" ]]; then
    printf 'Run through the training queue: smoke.sh CAMPAIGN PIN ATTEMPT SCENE_SHA256 LIGHTING_SHA256\n' >&2
    exit 2
fi
campaign=$1
pin=$2
attempt=$3
scene_sha256=$4
lighting_sha256=$5
vendor="$campaign/vendor/gsir"
run=$(dirname -- "$0")
python=.venv/bin/python

run_stage() {
    local mode=$1 stage=$2 output=$3
    shift 3
    local stage_dir="$attempt/$stage"
    local request="$stage_dir/request.json"
    local request_sha256
    "$python" -B "$run/make_request.py" stage \
        --mode "$mode" --stage "$stage" --campaign "$campaign" \
        --scene-sha256 "$scene_sha256" --lighting-sha256 "$lighting_sha256" \
        --pin "$pin" --request "$request" --output "$output" "$@"
    request_sha256=$(sha256sum "$request" | cut -d' ' -f1)
    "$python" -B "$run/run_gsir.py" \
        --vendor "$vendor" --pin "$pin" --request "$request" \
        --request-sha256 "$request_sha256" \
        --metrics "$stage_dir/metrics.jsonl" --receipt "$stage_dir/receipt.json"
}

# Each stage durably records its own result. B00 timing starts after the fixture exits successfully.
run_stage fixture fixture "$attempt/fixture/data"

geometry="$attempt/geometry/geometry.pt"
chunk="$attempt/bake/chunk.pt"
volume="$attempt/bake_join/volume.pt"
material="$attempt/material/material.pt"
run_stage smoke geometry "$geometry"
run_stage smoke bake "$chunk" --geometry "$geometry" --limit 64
run_stage smoke bake_join "$volume" --geometry "$geometry" --chunks "$chunk"
run_stage smoke bake_probe "$attempt/bake_probe/chunk.pt" --geometry "$geometry" --limit 32
run_stage smoke material "$material" --geometry "$geometry" --bake "$volume"
run_stage smoke relight "$attempt/relight/images" --material "$material" --bake "$volume"

#!/usr/bin/env bash
# Run from the checkout root in one exclusive training-queue job.
set -euo pipefail

: "${TENNIS_RUN_ID:?Run Co-DINO qualification in the training queue}"
: "${TENNIS_REPRO_DIR:?Missing queue reproduction directory}"
output=${1:?Pass the full-v1 output directory with both verified exports}
inputs=${2:?Pass the fixed timing input bundle directory}
runner="$(dirname -- "${BASH_SOURCE[0]}")/codino_run.sh"
realpath -e -- "$output" > "$TENNIS_REPRO_DIR/output_dir.txt"

status=0
for model in codino-swin-l codino-vit-l; do
    result="$output/$model/trt-workspace-4gib"
    engine="$result/engine-b1"
    log="$result/build-b1.log"
    if [[ -e "$log" ]]; then
        printf '%s build log already exists: %s\n' "$model" "$log" >&2
        status=1
        continue
    fi
    if bash "$runner" "$model" build --batch-size 1 --workspace-gib 4 \
        --diagnostic-optimization-level 3 --engine-dir "$engine" \
        --receipt "$result/build-b1.json" > "$log" 2>&1; then
        printf '%s build passed. Running PT16 and reversed-order parity.\n' "$model"
        bash "$runner" "$model" parity --batch-size 1 --engine-dir "$engine" \
            --inputs "$inputs" --output "$result/parity-b1.json" || status=1
    else
        printf '%s build failed with exit %s. Log: %s\n' "$model" "$?" "$log" >&2
        if [[ -f "$log" ]]; then
            grep -E 'Exceeded mem budget|Skipping tactic|Error Code|14 GiB|14-minute limit' "$log" || true
            tail -n 1 "$log" | cut -c 1-1000
        fi
        status=1
    fi
done
exit "$status"

#!/usr/bin/env bash
# Run from the checkout root in one exclusive training-queue job.
set -euo pipefail

: "${TENNIS_RUN_ID:?Run Co-DINO measurements in the training queue}"
: "${TENNIS_REPRO_DIR:?Missing queue reproduction directory}"
output=${1:?Pass the full-v1 output directory with both qualified builds}
inputs=${2:?Pass the fixed timing input bundle directory}
runner="$(dirname -- "${BASH_SOURCE[0]}")/codino_run.sh"
realpath -e -- "$output" > "$TENNIS_REPRO_DIR/output_dir.txt"

status=0
for model in codino-swin-l codino-vit-l; do
    result="$output/$model"
    built="$result/trt-workspace-4gib"
    measurement="$result/trt16-parity-failed-diagnostic"
    condition=(--backend TRT16 --engine-dir "$built/engine-b1" --parity "$built/parity-b1.json"
        --parity-failed-diagnostic --output "$measurement")
    bash "$runner" "$model" accuracy "${condition[@]}" || status=1
    bash "$runner" "$model" speed "${condition[@]}" --batch-size 1 --inputs "$inputs" \
        --conversion "$result/onnx-b1.json" --conversion "$built/build-b1.json" || status=1
done
exit "$status"

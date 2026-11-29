#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if [[ $# == 1 && $1 == verify ]]; then
    cd "$SCRIPT_DIR"
    sha256sum --strict -c evidence-sha256.txt
    exit
fi
if [[ $# != 6 || $1 != run ]]; then
    printf '%s\n' 'Usage: repro.sh verify' \
        '       repro.sh run IMPLEMENTATION_CHECKOUT BENCHMARKS ORIGINAL_RECORDING BODY_MODELS NEW_OUTPUT' >&2
    exit 2
fi

implementation=$(realpath -- "$2")
benchmarks=$(realpath -- "$3")
recording=$(realpath -- "$4")
body_models=$(realpath -- "$5")
output=$(realpath --canonicalize-missing -- "$6")
v5="$benchmarks/multiview-v5"
head=$(git -C "$implementation" rev-parse HEAD)
if [[ $head != 3f81fda3a8c7055cfe440226a5e155e47cf00cda ]] ||
   [[ -n $(git -C "$implementation" status --porcelain --untracked-files=no -- src) ]]; then
    printf '%s\n' 'Use the pinned implementation commit with a clean src tree.' >&2
    exit 2
fi

mkdir -- "$output"
(cd "$v5" && sha256sum --strict -c SHA256SUMS > "$output/release-sha256.log")
(cd "$recording" && sha256sum cam0.mp4 cam1.mp4 cam2.mp4 cam3.mp4 > "$output/original-sha256.txt")

cd "$implementation"
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python=.venv/bin/python
"$python" "$SCRIPT_DIR/study.py" pin \
    --benchmark "$v5" --v1 "$benchmarks/multiview-v1" --split "$SCRIPT_DIR/split.json" \
    --verified-log "$output/release-sha256.log" --raw-sums "$output/original-sha256.txt" \
    --body-models "$body_models" --output "$output/manifest.json"
pin_sha=$(sha256sum "$output/manifest.json" | cut -d' ' -f1)
inputs=(--benchmark "$v5" --manifest "$output/manifest.json" --manifest-sha256 "$pin_sha")
"$python" "$SCRIPT_DIR/study.py" scan "${inputs[@]}" --body-models "$body_models" \
    --clip video_000/clip_000 --output "$output/pilot"
"$python" "$SCRIPT_DIR/study.py" scan "${inputs[@]}" --body-models "$body_models" \
    --saved-only --output "$output/saved-coverage"
"$python" "$SCRIPT_DIR/study.py" scan "${inputs[@]}" --body-models "$body_models" \
    --reuse-scan "$output/pilot" --first video_000/clip_000 --first video_000/clip_016 \
    --first video_000/clip_064 --output "$output/s0-69"
"$python" "$SCRIPT_DIR/diagnose.py" "${inputs[@]}" --traces "$output/s0-69" --output "$output/review"
"$python" "$SCRIPT_DIR/audit_replay.py" "${inputs[@]}" --traces "$output/s0-69" \
    --review "$output/review" --output "$output/s0-audit.json"
for windows in diagnostic-windows outage-window; do
    "$python" "$SCRIPT_DIR/render_diagnostics.py" "${inputs[@]}" --body-models "$body_models" \
        --windows "$SCRIPT_DIR/$windows.json" --traces "$output/s0-69" --output "$output/$windows"
done
"$python" "$SCRIPT_DIR/render_diagnostics.py" "${inputs[@]}" --body-models "$body_models" \
    --windows "$output/review/review_windows.json" --traces "$output/s0-69" --output "$output/representatives"

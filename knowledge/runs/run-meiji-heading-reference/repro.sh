#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(git -C "$script_dir" rev-parse --show-toplevel)

if [[ $# == 1 && $1 == verify ]]; then
    cd "$repo"
    bash knowledge/runs/run-meiji-body-placement-diagnosis/repro.sh verify
    cd "$script_dir"
    sha256sum --strict -c evidence-sha256.txt
    exit
fi
if [[ $# != 6 ]]; then
    printf '%s\n' 'Usage: repro.sh verify' \
        '       repro.sh BENCHMARKS REPLAY_ROOT D0_TABLE BODY_MODELS VERIFIED_RELEASE_LOG NEW_OUTPUT' >&2
    exit 2
fi

benchmarks=$(realpath -- "$1")
replay=$(realpath -- "$2")
d0=$(realpath -- "$3")
body_models=$(realpath -- "$4")
verified_log=$(realpath -- "$5")
output=$(realpath --canonicalize-missing -- "$6")

cd "$repo"
mkdir -- "$output"
export PYTHONPATH=.:knowledge/runs/run-meiji-body-placement-diagnosis
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

.venv/bin/python knowledge/runs/run-meiji-body-placement-diagnosis/study.py pin \
    --benchmark "$benchmarks/multiview-v5" --v1 "$benchmarks/multiview-v1" \
    --split knowledge/runs/run-meiji-body-placement-diagnosis/split.json \
    --verified-log "$verified_log" \
    --raw-sums "$replay/recording-sha256.txt" --body-models "$body_models" \
    --output "$output/input-pin.json"
.venv/bin/python knowledge/runs/run-meiji-heading-reference/validate_heading.py \
    "$benchmarks/multiview-v5" "$output/input-pin.json" "$replay/s0-69" \
    "$d0" "$body_models" "$output"

#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 6 ]]; then
    printf '%s\n' 'Usage from the implementation checkout: repro.sh BENCHMARKS REPLAY_ROOT D0_TABLE BODY_MODELS VERIFIED_RELEASE_LOG NEW_OUTPUT' >&2
    exit 2
fi

script_dir=$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(git rev-parse --show-toplevel)
benchmarks=$(realpath -- "$1")
replay=$(realpath -- "$2")
d0=$(realpath -- "$3")
body_models=$(realpath -- "$4")
verified_log=$(realpath -- "$5")
output=$(realpath --canonicalize-missing -- "$6")
diagnostics_commit=b37dbe3e6681af4a618d2c93638965ca2e24aa92
diagnostics_dir=knowledge/runs/run-meiji-body-placement-diagnosis

cd "$repo"
mkdir -- "$output"
git archive --format=tar "$diagnostics_commit" "$diagnostics_dir" | tar -xf - -C "$output"
study="$output/$diagnostics_dir"
export PYTHONPATH="$repo:$study"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

.venv/bin/python "$study/study.py" pin \
    --benchmark "$benchmarks/multiview-v5" --v1 "$benchmarks/multiview-v1" \
    --split "$study/split.json" --verified-log "$verified_log" \
    --raw-sums "$replay/recording-sha256.txt" --body-models "$body_models" \
    --output "$output/input-pin.json"
.venv/bin/python "$script_dir/validate_heading.py" \
    "$benchmarks/multiview-v5" "$output/input-pin.json" "$replay/s0-69" \
    "$d0" "$body_models" "$output"

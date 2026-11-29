#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(git -C "$script_dir" rev-parse --show-toplevel)

if [[ $# -lt 4 ]]; then
    printf '%s\n' 'Usage: repro.sh pin BENCHMARKS BODY_MODELS OUTPUT' \
        '       repro.sh {pilot|phase1} BENCHMARKS BODY_MODELS OUTPUT CPU_SECONDS [WORKERS]' >&2
    exit 2
fi
mode=$1
benchmarks=$(realpath -- "$2")
models=$(realpath -- "$3")
out=$(realpath --canonicalize-missing -- "$4")
benchmark="$benchmarks/multiview-v5"

cd "$repo"
export PYTHONPATH="$repo"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python=.venv/bin/python

if [[ $mode == pin && $# == 4 ]]; then
    exec "$python" "$script_dir/fixed_inputs.py" --benchmark "$benchmark" \
        --v1 "$benchmarks/multiview-v1" --body-models "$models" --output "$out"
fi
if [[ ( $mode != phase1 && $mode != pilot ) || $# -lt 5 || $# -gt 6 ]]; then
    printf '%s\n' 'Expected pin, pilot, or phase1 and its required arguments.' >&2
    exit 2
fi

shared=(--input-receipt "$out/input-receipt.json")
replay=(--replay "$out/replay")
runner=("$python" "$script_dir/replay_comparison.py" "${shared[@]}" \
    --benchmark "$benchmark" --body-models "$models" --output "$out/replay" \
    --cpu-budget-seconds "$5" --workers "${6:-2}" --reuse)
if [[ $mode == pilot ]]; then
    exec "${runner[@]}" --pilot-only
fi

"${runner[@]}"
"$python" "$script_dir/summarize.py" "${shared[@]}" "${replay[@]}" --output "$out/phase1"
"$python" "$script_dir/render_comparison.py" "${shared[@]}" "${replay[@]}" \
    --benchmark "$benchmark" --output "$out/preview"

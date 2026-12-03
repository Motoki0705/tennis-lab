#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)

if [[ $# -lt 4 ]]; then
    printf '%s\n' 'Usage: repro.sh {pin|validation|recovery|verify-final} BENCHMARKS BODY_MODELS OUTPUT' \
        '       repro.sh {pilot|phase1} BENCHMARKS BODY_MODELS OUTPUT CPU_SECONDS [WORKERS]' \
        '       repro.sh test BENCHMARKS BODY_MODELS OUTPUT DECISION_COMMIT [WORKERS]' \
        '       repro.sh finalize-test BENCHMARKS BODY_MODELS OUTPUT DECISION_COMMIT' >&2
    exit 2
fi
mode=$1
benchmarks=$(realpath -- "$2")
models=$(realpath -- "$3")
out=$(realpath --canonicalize-missing -- "$4")
benchmark="$benchmarks/multiview-v5"

cd "$repo"
export PYTHONPATH="$PWD"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python=.venv/bin/python

if [[ $mode == pin && $# == 4 ]]; then
    exec "$python" "$SCRIPT_DIR/fixed_inputs.py" --benchmark "$benchmark" \
        --v1 "$benchmarks/multiview-v1" --body-models "$models" --output "$out"
fi
if [[ $mode == validation && $# == 4 ]]; then
    exec "$python" "$SCRIPT_DIR/validation_decision.py" "$out" "$benchmark" "$out/validation-decision"
fi
if [[ $mode == recovery && $# == 4 ]]; then
    exec "$python" "$SCRIPT_DIR/render_recovery.py" "$benchmark" "$models" "$out/replay" "$out/recovery-review"
fi
if [[ $mode == test && ( $# == 5 || $# == 6 ) ]]; then
    exec "$python" "$SCRIPT_DIR/replay_holdout.py" "$benchmark" "$models" "$out/test" "$5" --workers "${6:-2}"
fi
if [[ $mode == finalize-test && $# == 5 ]]; then
    exec "$python" "$SCRIPT_DIR/replay_holdout.py" "$benchmark" "$models" "$out/test" "$5" --finalize-existing
fi
if [[ $mode == verify-final && $# == 4 ]]; then
    "$python" "$SCRIPT_DIR/record_phase1.py" --output "$out" --destination "$SCRIPT_DIR/phase1" --body-models "$models" --verify
    "$python" "$SCRIPT_DIR/record_s1_orientation.py" --output "$out" --destination "$SCRIPT_DIR/s1-orientation" \
        --renderer-commit 183fe8706b08d996cce55dfdf117184c81cd5317 --verify
    exec "$python" "$SCRIPT_DIR/verify_final.py" "$benchmark" "$out"
fi
if [[ ( $mode != phase1 && $mode != pilot ) || $# -lt 5 || $# -gt 6 ]]; then
    printf '%s\n' 'Unexpected mode or number of arguments.' >&2
    exit 2
fi

shared=(--input-receipt "$out/input-receipt.json")
replay=(--replay "$out/replay")
runner=("$python" "$SCRIPT_DIR/replay_comparison.py" "${shared[@]}" \
    --benchmark "$benchmark" --body-models "$models" --output "$out/replay" \
    --cpu-budget-seconds "$5" --workers "${6:-2}" --reuse)
if [[ $mode == pilot ]]; then
    exec "${runner[@]}" --pilot-only
fi

"${runner[@]}"
"$python" "$SCRIPT_DIR/summarize.py" "${shared[@]}" "${replay[@]}" --output "$out/phase1"
"$python" "$SCRIPT_DIR/render_comparison.py" "${shared[@]}" "${replay[@]}" \
    --benchmark "$benchmark" --output "$out/preview"

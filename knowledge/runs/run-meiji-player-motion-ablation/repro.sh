#!/usr/bin/env bash
# Run from the clean historical checkout with a separate output parent.
set -euo pipefail

preflight=()
if [[ "${1:-}" == --check-only ]]; then
    preflight=(--check-only)
    shift
fi
if [[ "$#" != 6 ]]; then
    echo "Usage: repro.sh [--check-only] BENCHMARK TRACKS FACES S0_TRACES STORES OUTPUT_PARENT" >&2
    exit 2
fi
if [[ "$(git rev-parse HEAD)" != 4004ac4acaf086a8511c62695fb6c29200720387 ]]; then
    echo "Run from the historical test checkout at 4004ac4acaf086a8511c62695fb6c29200720387." >&2
    exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
(cd -- "$SCRIPT_DIR" && sha256sum --quiet --strict --check evidence-sha256.txt)
mkdir -p -- "$6"
scratch="$(mktemp -d -- "$6/meiji-player-motion.XXXXXX")"
cp -R -- "$SCRIPT_DIR/replay/." "$scratch/"
cp -- "$SCRIPT_DIR/validation-record-draft.json" "$SCRIPT_DIR/validation-record-draft-evidence.json" \
    "$SCRIPT_DIR/turn6-preregistration.json" "$SCRIPT_DIR/turn3-validation-summary.json" \
    "$SCRIPT_DIR/turn4-validation-decisions.json" "$scratch/"
cp -R -- "$SCRIPT_DIR/turn2" "$scratch/"
cp -- knowledge/runs/run-i2743-player-motion-d0/evaluation-manifest.json "$scratch/"
printf 'Output directory: %s\n' "$scratch"

export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python "$scratch/turn6_run.py" --benchmark "$1" --tracks "$2" --faces "$3" --trace "$4" "${preflight[@]}"
if [[ "${#preflight[@]}" == 0 ]]; then
    score_inputs=(--benchmark "$1" --tracks "$2" --trace "$4" --stores "$5")
    .venv/bin/python "$scratch/turn6_score.py" "${score_inputs[@]}" --output "$scratch/turn6-test-scored"
    .venv/bin/python "$scratch/turn6_summary.py" --scored "$scratch/turn6-test-scored"
fi

#!/usr/bin/env bash
# Run from a clean implementation worktree with the experiment bundle available.
set -euo pipefail
: "${OUT:?}"
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LINE_REVIEW="$SCRIPT_DIR/line-review"
EVIDENCE="$LINE_REVIEW/observations"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
test "$(git rev-parse HEAD)" = 4d30b328039fc3f31f74e4f1abf8829abb21c63a
git diff --quiet HEAD
mkdir -p "$OUT"

for seed in 3802 74197; do
  .venv/bin/python "$SCRIPT_DIR/verify_line_bracket.py" \
    --train-report "$LINE_REVIEW/train.json" --mode baseline --seed "$seed" --output "$OUT/baseline-$seed"
done
for seed in 3802 62587; do
  .venv/bin/python "$SCRIPT_DIR/diagnose_bracket_residual.py" \
    --train-report "$LINE_REVIEW/train.json" \
    --baseline "$LINE_REVIEW/intersections/retained-$seed.json" --output "$OUT/residual-$seed.json"
done
(
  git apply --check "$EVIDENCE/candidate.patch"
  git apply "$EVIDENCE/candidate.patch"
  trap 'git apply --reverse "$EVIDENCE/candidate.patch"' EXIT
  for seed in 3802 74197; do
    .venv/bin/python "$SCRIPT_DIR/verify_line_bracket.py" \
      --train-report "$LINE_REVIEW/train.json" --mode bracket --seed "$seed" --output "$OUT/bracket-$seed"
    .venv/bin/python "$SCRIPT_DIR/compare_line_bracket.py" \
      "$OUT/baseline-$seed" "$OUT/bracket-$seed" "$OUT/comparison-$seed.json"
  done
)
git diff --quiet HEAD
(
  cd "$OUT"
  sha256sum --check "$EVIDENCE/SHA256SUMS.txt"
)

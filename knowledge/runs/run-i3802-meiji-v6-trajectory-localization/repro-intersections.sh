#!/usr/bin/env bash
# Run from a clean implementation worktree with the experiment bundle available.
set -euo pipefail
: "${OUT:?}"
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EVIDENCE="$SCRIPT_DIR/line-review/intersections"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
git diff --quiet HEAD

case "${1:?expected candidate or retained}" in
  candidate)
    test "$(git rev-parse HEAD)" = 2f5f7244af7269bccb291c86eae78668f9b1575f
    git apply --check "$EVIDENCE/candidate.patch"
    git apply "$EVIDENCE/candidate.patch"
    trap 'git apply --reverse "$EVIDENCE/candidate.patch"' EXIT
    ;;
  retained)
    test "$(git rev-parse HEAD)" = 4d30b328039fc3f31f74e4f1abf8829abb21c63a
    ;;
  *) exit 2 ;;
esac

for seed in 3802 62587; do
  .venv/bin/python "$SCRIPT_DIR/verify_line_intervals.py" --seed "$seed" \
    --train-report "$SCRIPT_DIR/line-review/train.json" --output "$OUT/synthetic-$seed"
done

(
  cd "$OUT"
  sha256sum --check "$EVIDENCE/SHA256SUMS-$1.txt"
)

#!/usr/bin/env bash
# Run from the implementation checkout with the experiment bundle available.
set -euo pipefail
: "${OUT:?}"
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EVIDENCE="$SCRIPT_DIR/line-review"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PGOPTIONS="-c default_transaction_read_only=on"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

case "${1:?expected before-guard or final}" in
  before-guard)
    test "$(git rev-parse HEAD)" = d159d67e3cf770faeab616c0b2be5364e74c3ba1
    : "${DATA_ROOT:?}" "${REVIEWED_DB_URL:?}"
    .venv/bin/python "$SCRIPT_DIR/verify_line.py" --part train \
      --release "$DATA_ROOT/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6" \
      --current "$SCRIPT_DIR/line-references.csv" --output "$OUT"
    .venv/bin/python "$SCRIPT_DIR/verify_line.py" --part synthetic \
      --train-report "$OUT/train.json" --output "$OUT/synthetic-3802"
    ;;
  final)
    test "$(git rev-parse HEAD)" = 9a23b52d9da3f6ce93c71ff3ae4b8f95fa7bcc98
    : "${DATA_ROOT:?}" "${REVIEWED_DB_URL:?}" "${AUTO_DB_URL:?}"
    .venv/bin/python "$SCRIPT_DIR/replay.py" \
      --release "$DATA_ROOT/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6" \
      --output "$OUT/v6"
    .venv/bin/python "$SCRIPT_DIR/verify_line.py" --part val \
      --initial "$EVIDENCE/initial-line-references.csv" \
      --current "$OUT/v6/line-references.csv" --output "$OUT"
    for seed in 3802 14731; do
      .venv/bin/python "$SCRIPT_DIR/verify_line.py" --part synthetic --seed "$seed" \
        --train-report "$EVIDENCE/train.json" --output "$OUT/synthetic-$seed"
    done
    ;;
  *)
    exit 2
    ;;
esac

(
  cd "$OUT"
  sha256sum --check "$EVIDENCE/SHA256SUMS-$1.txt"
)

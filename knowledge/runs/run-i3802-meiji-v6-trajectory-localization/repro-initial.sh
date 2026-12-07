#!/usr/bin/env bash
# Run from the implementation checkout with this bundle available.
set -euo pipefail
: "${OUT:?}" "${DATA_ROOT:?}" "${REVIEWED_DB_URL:?}" "${AUTO_DB_URL:?}"
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PGOPTIONS="-c default_transaction_read_only=on"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python "$SCRIPT_DIR/replay.py" \
  --release "$DATA_ROOT/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6" \
  --output "$OUT"
(
  cd "$OUT"
  sha256sum --check "$SCRIPT_DIR/SHA256SUMS.txt"
)

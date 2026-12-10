#!/usr/bin/env bash
# Run in the recorded implementation checkout with the knowledge bundle mounted.
set -euo pipefail
: "${OUT:?}" "${V2_DIR:?}" "${DATA_ROOT:?}" "${FACT_POLICY:?}"
: "${DATABASE_URL:?}" "${FACTS_REFERENCE_DATABASE_URL:?}"
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PGOPTIONS="-c default_transaction_read_only=on"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT"
.venv/bin/python -m src.tasks.event_vlm.db_qa snapshot \
  --match-context 1 --owner-team 1 --output "$OUT/reviewed-sequence-snapshot.json"
.venv/bin/python -m src.tasks.event_vlm.db_qa generate \
  --snapshot "$OUT/reviewed-sequence-snapshot.json" \
  --snapshot-sha256 13fc68f6abf47f7dc4aab05c6828482e672eb56c99e3e4ca82b25cc083c4aeaa \
  --policy "$FACT_POLICY" --output "$OUT/meiji-v6-db-qa-ledger-v3"
.venv/bin/python "$SCRIPT_DIR/compare.py" \
  --snapshot "$OUT/reviewed-sequence-snapshot.json" --policy "$FACT_POLICY" \
  --old "$V2_DIR" --new "$OUT/meiji-v6-db-qa-ledger-v3" \
  --benchmark "$DATA_ROOT/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6" \
  --hitter-reference knowledge/runs/run-i3276-meiji-v6-analytics/hitter-reference-v6.csv \
  --output "$OUT"
(
  cd "$OUT"
  sha256sum --check "$SCRIPT_DIR/SHA256SUMS.txt"
)

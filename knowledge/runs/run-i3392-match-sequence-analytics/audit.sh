#!/usr/bin/env bash
# Compare the frozen observed C18 condition, then score the integrated code once.
set -euo pipefail
: "${DATA_ROOT:?}" "${OWNER:?}" "${OUT:?}" "${DATABASE_URL:?}"
: "${BUILD_DIR:?}" "${C16_PLAYER:?}" "${C18_CHECKOUT:?}" "${C18_FIXED_REPORT:?}"
repo="$PWD"
run="$repo/knowledge/runs/run-i3392-match-sequence-analytics"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$OUT"
test ! -e "$OUT/integrated-report.json"
(
  cd "$C18_CHECKOUT"
  export PYTHONPATH="$PWD:$PYTHONPATH"
  "$repo/.venv/bin/python" "$run/c18_reference.py" \
    --meiji-root "$DATA_ROOT/tennis_multiview/processed/meiji_4cam" --players "$C16_PLAYER"
) > "$OUT/c18-observed-facts.json"
.venv/bin/python "$run/audit_db.py" "$OUT/c18-observed-facts.json" --owner "$OWNER" \
  --sequence-run "$(jq -er .sequence_run_id "$BUILD_DIR/ingest.json")" \
  --build-head "$(cat "$BUILD_DIR/implementation-head")" > "$OUT/db-audit.json"
.venv/bin/python "$run/c18_parity.py" --players "$C16_PLAYER" --recorded "$C18_FIXED_REPORT" \
  --out "$OUT/integrated-report.json" > "$OUT/c18-parity.json"
cat "$OUT/db-audit.json" "$OUT/c18-parity.json"

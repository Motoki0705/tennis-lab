#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${OUT:?Output directory}" "${DATA_ROOT:?Meiji data root}"
implementation=248b8de0c2ee88146e278577cd62e27fc0b24c86
if [[ $(git rev-parse HEAD) != "$implementation" ]]; then
    cat >&2 <<'CHECKOUT'
Run this record in a dedicated checkout at the measured revision.
git checkout 248b8de0c2ee88146e278577cd62e27fc0b24c86
CHECKOUT
    exit 1
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
DATA_ROOT=$(realpath "$DATA_ROOT")
OUT=$(realpath --canonicalize-missing "$OUT")
mkdir -p "$OUT"

case "$*" in
    '')
        : "${C16_PLAYER:?Pinned C16 player observations}"
        : "${TENNIS_WEB_DB_CONTAINER:?New dedicated database name}" "${TENNIS_WEB_DB_OWNER:?Dedicated owner label}"
        OUT="$OUT/after" /usr/bin/time -f '%e' -o "$OUT/after.seconds" \
            bash scripts/prepare_meiji_v6_analytics.sh --complete
        BEFORE="$OUT/before" /usr/bin/time -f '%e' -o "$OUT/before.seconds" \
            bash "$SCRIPT_DIR/capture-before.sh"
        before="$OUT/before"
        after="$OUT/after"
        ;;
    --compare-only)
        : "${BEFORE:?Captured fixed baseline directory}" "${AFTER:?Captured remeasurement directory}"
        before=$(realpath "$BEFORE")
        after=$(realpath "$AFTER")
        ;;
    *) printf '%s\n' 'Usage: repro.sh [--compare-only]' >&2; exit 2 ;;
esac

test "$(cat "$after/reviewed/implementation-head")" = "$implementation"
(cd "$after" && sha256sum --check --quiet outputs.sha256)
port=$(jq -er .port "$after/database.json")
match=$(jq -er .match_context_id "$after/gt-ingest.json")
PGOPTIONS='-c default_transaction_read_only=on' \
    DATABASE_URL="postgresql+psycopg://tennis_web_builder:tennis_web_builder@127.0.0.1:$port/tennis_analytics" \
    .venv/bin/python -m src.tasks.event_vlm.db_qa snapshot --match-context "$match" --owner-team 1 \
    --output "$OUT/reference-snapshot.json" > "$OUT/reference-receipt.json"
release="$DATA_ROOT/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6"
hitter="$PWD/knowledge/runs/run-i3276-meiji-v6-analytics/hitter-reference-v6.csv"
/usr/bin/time -f '%e' -o "$OUT/comparison.seconds" \
    .venv/bin/python "$SCRIPT_DIR/compare.py" --before "$before" --after "$after" \
    --truth "$OUT/reference-snapshot.json" --benchmark "$release" --hitter "$hitter" --output "$OUT"
.venv/bin/python "$SCRIPT_DIR/tables.py" "$OUT"
(
    cd "$OUT"
    sha256sum reference-snapshot.json before_after.json line_review.json statistics_changed.json facts.csv point-comparison.csv report.md \
        > comparison.sha256
)

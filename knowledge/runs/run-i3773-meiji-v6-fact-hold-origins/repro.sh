#!/usr/bin/env bash
set -euo pipefail
# Run from the record checkout. The two read-only URLs point to the same prepared V6 build.
: "${OUT:?New output directory}" "${DATA_ROOT:?Pinned Meiji inputs}" \
    "${DATABASE_URL_REVIEWED_V6:?Reviewed database URL}" "${DATABASE_URL_AUTO_V6:?Auto and GT database URL}"
case "${1:-}" in
    ''|--capture) ;;
    *) exit 2 ;;
esac
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUT="$(realpath -m "$OUT")"
mkdir -p "$OUT"
base=$(jq -er .baseline_head "$SCRIPT_DIR/receipts.json")
implementation=$(jq -er .implementation_head "$SCRIPT_DIR/receipts.json")
export V6_GT_SHA256
V6_GT_SHA256=$(jq -er .terminal_gt_sha256 "$SCRIPT_DIR/receipts.json")
baseline_source="$(mktemp -d "$OUT/baseline-source.XXXXXXXX")"
implementation_source="$(mktemp -d "$OUT/implementation-source.XXXXXXXX")"
git archive "$base" src | tar -x -C "$baseline_source"
git archive "$implementation" src | tar -x -C "$implementation_source"

capture() {
    local mode=$1
    bash "$SCRIPT_DIR/capture.sh" before "$baseline_source" "$mode"
    bash "$SCRIPT_DIR/capture.sh" after "$implementation_source" "$mode"
}
capture reviewed_sequence &
reviewed_pid=$!
capture auto &
auto_pid=$!
status=0
wait "$reviewed_pid" || status=$?
wait "$auto_pid" || status=$?
test "$status" = 0
.venv/bin/python "$SCRIPT_DIR/verify.py" "$OUT" "$implementation_source/src/tennis_scene/analytics/README.md" > "$OUT/comparison.json"
if [[ "${1:-}" != --capture ]]; then
    cmp "$SCRIPT_DIR/comparison.json" "$OUT/comparison.json"
fi

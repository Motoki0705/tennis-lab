#!/usr/bin/env bash
# Run from the pinned implementation checkout against the dedicated Auto/GT database.
set -euo pipefail
: "${DATA_ROOT:?}" "${OUT:?}" "${DATABASE_URL:?}" "${TENNIS_ANALYTICS_EXPECTED_CLUSTER:?}"
run_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
    ''|--capture) ;;
    *) exit 2 ;;
esac
test "$(git rev-parse HEAD)" = "$(jq -er .implementation_head "$run_dir/receipts.json")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
manifest=$(jq -er .manifest_sha256 "$run_dir/receipts.json")
links=$(jq -er .identity_links_sha256 "$run_dir/receipts.json")
root="$DATA_ROOT/tennis_multiview/processed/meiji_4cam"
release="$root/benchmarks/multiview-v6"
py=.venv/bin/python
mkdir -p "$OUT"
"$py" -m src.tennis_scene.analytics ingest \
    --mode auto --clip-boundaries observed --owner-team 1 \
    --release-root "$release" --manifest-sha256 "$manifest" \
    --match-settings knowledge/runs/run-i2935-v5-analytics-modes/match-settings.json \
    --auto-identity-dir "$root/benchmarks/multiview-v6-identity/$manifest/match_default" \
    --identity-links-sha256 "$links" > "$OUT/observed-ingest.json"
"$py" "$run_dir/control_empty_clip.py"
export PGOPTIONS='-c default_transaction_read_only=on'
for case in observed controlled; do
    match=$(jq -er .match_context_id "$OUT/$case-ingest.json")
    "$py" "$run_dir/export_observed.py" "$match" "$release" "$manifest" "$DATA_ROOT" "$OUT/$case-scenes.json"
done
"$py" "$run_dir/verify.py" --observed "$OUT" > "$OUT/observed-sequence.json"
if [[ "${1:-}" != --capture ]]; then
    cmp "$run_dir/measured/observed-sequence.json" "$OUT/observed-sequence.json"
fi

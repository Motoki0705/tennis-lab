#!/usr/bin/env bash
# Run from the implementation checkout against the dedicated PostgreSQL scopes.
set -euo pipefail
: "${OUT:?}" "${DATA_ROOT:?}" "${AUDIT_MODE:?}" "${DATABASE_URL:?}"
case "$AUDIT_MODE" in
  reviewed_sequence) : "${FACTS_REFERENCE_DATABASE_URL:?}";;
  auto) unset FACTS_REFERENCE_DATABASE_URL;;
  *) echo "Unsupported audit mode $AUDIT_MODE" >&2; exit 2;;
esac
export PGOPTIONS="-c default_transaction_read_only=on"
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
manifest=24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
terminal_gt=897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654
hitter=knowledge/runs/run-i3276-meiji-v6-analytics/hitter-reference-v6.csv
hitter_pin=6d43d84a77379d11b8d890b3ea310c12a0163dd0c035fc6e931a56345891acd2
release="$DATA_ROOT/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6"
mkdir -p "$OUT"
stem="$OUT/$AUDIT_MODE"
git rev-parse HEAD > "$stem-head"
cli=(.venv/bin/python -m src.tennis_scene.analytics facts)
scope=(--match-context 1 --owner-team 1)
audit=(audit "${scope[@]}" --reference-match-context 2 --benchmark "$release" --manifest-sha256 "$manifest"
  --terminal-gt-sha256 "$terminal_gt" --hitter-reference "$hitter" --hitter-reference-sha256 "$hitter_pin"
  --data-root "$DATA_ROOT")
/usr/bin/time -f '%e' -o "$stem-audit.seconds" "${cli[@]}" "${audit[@]}" > "$stem-audit.json"
"${cli[@]}" policy derive --audit "$stem-audit.json" --output "$stem-policy.json"
"${cli[@]}" policy derive --audit "$stem-audit.json" --output "$stem-policy-repeat.json"
cmp "$stem-policy.json" "$stem-policy-repeat.json"
/usr/bin/time -f '%e' -o "$stem-scenes.seconds" "${cli[@]}" "${audit[@]}" --policy "$stem-policy.json" \
  --comparison-output "$stem-comparison.json" --scenes-output "$stem-scenes.json" > "$stem-audit-repeat.json"
cmp "$stem-audit.json" "$stem-audit-repeat.json"
"${cli[@]}" export "${scope[@]}" > "$stem-facts.json"
for mode in strict teacher practical; do
  "${cli[@]}" read "${scope[@]}" --mode "$mode" --policy "$stem-policy.json" > "$stem-$mode.json"
done
test "$(git rev-parse HEAD)" = "$(cat "$stem-head")"

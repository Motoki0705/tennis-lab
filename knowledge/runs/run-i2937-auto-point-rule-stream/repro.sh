#!/usr/bin/env bash
# Run from the implementation checkout with DATABASE_URL and an existing owner team.
# The C2 input is the Auto metrics.json from run-i2935-v5-analytics-modes.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
owner=${OWNER:?owner team id}
links=${LINKS:?directory containing the pinned auto_link sidecars}
out=${OUT:?output directory}
c2=${C2_AUTO_METRICS:?C2 statistics v7 Auto metrics.json}
meiji=data/tennis_multiview/processed/meiji_4cam
release="$meiji/benchmarks/multiview-v5"
pin=50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7
link_pin=960d652cb89fb554460bf7c252a47a4f9ba894b6d0a2b00e9e66b52b3d1ab5c8
terminal_pin=6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02
serves_pin=95e39faefa2e6b18fde183207805982e4cede751216139303ddc4848dbb177b1
py=.venv/bin/python
analytics() {
  "$py" -m src.tennis_scene.analytics "$@"
}

mkdir -p -- "$out"
git rev-parse HEAD > "$out/implementation-head.txt"
analytics db upgrade
analytics db check
for boundaries in oracle observed; do
  dir="$out/auto-$boundaries"
  mkdir -p -- "$dir"
  /usr/bin/time -f '%e' -o "$dir/ingest-seconds.txt" \
    "$py" -m src.tennis_scene.analytics ingest --mode auto --release-root "$release" \
    --manifest-sha256 "$pin" --clip-boundaries "$boundaries" \
    --match-settings "$SCRIPT_DIR/match-settings.json" \
    --auto-identity-dir "$links" --identity-links-sha256 "$link_pin" \
    --owner-team "$owner" > "$dir/ingest.json"
  run=$(jq -er .ingest_run_id "$dir/ingest.json")
  match=$(jq -er .match_context_id "$dir/ingest.json")
  /usr/bin/time -f '%e' -o "$dir/metrics-seconds.txt" \
    "$py" -m src.tennis_scene.analytics metrics generate --mode auto --owner-team "$owner" \
    --match-context "$match" --manifest-sha256 "$pin" --identity-manifest-sha256 "$pin" \
    > "$dir/metrics.json"
  /usr/bin/time -f '%e' -o "$dir/evaluation-seconds.txt" \
    "$py" -m src.tennis_scene.analytics.point_outcome evaluate-stored \
    --benchmark "$meiji/benchmarks/multiview-v4" --projects "$meiji/projects.json" \
    --terminal-gt "$meiji/point_outcome_gt/terminal_cause_gt.v1.json" \
    --terminal-gt-sha256 "$terminal_pin" \
    --serve-observations "$meiji/point_outcome_gt/observations_v1/serves.tsv" \
    --serve-observations-sha256 "$serves_pin" --ingest-run "$run" --owner-team "$owner" \
    > "$dir/evaluation.json"
  if [[ "$boundaries" == oracle ]]; then
    analytics export --match-context "$match" --owner-team "$owner" > "$dir/scope.json"
  fi
done
"$py" "$SCRIPT_DIR/compare.py" "$c2" "$out/auto-oracle/metrics.json" \
  "$out/auto-observed/metrics.json" > "$out/comparison.json"
"$py" "$SCRIPT_DIR/summarize.py" "$out/auto-oracle/evaluation.json" \
  "$out/auto-observed/evaluation.json" "$out/comparison.json" > "$out/metrics.json"
audit_args=(
  --meiji "$meiji"
  --scope "$out/auto-oracle/scope.json"
  --evaluation "$out/auto-oracle/evaluation.json"
  --metrics "$out/auto-oracle/metrics.json"
  --output "$out/confirmation-audit.json"
)
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" "$py" "$SCRIPT_DIR/audit_confirmation.py" "${audit_args[@]}"

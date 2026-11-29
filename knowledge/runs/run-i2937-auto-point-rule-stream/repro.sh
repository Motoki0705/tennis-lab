#!/usr/bin/env bash
# #2937: Auto ingest with the point state machine on the Meiji v5 release (CPU only),
# its statistics, and the stored evaluation against the frozen V4 references.
# Run from the repository root with DATABASE_URL pointing at an upgraded analytics DB.
#   OWNER=<team id> LINKS=<auto_link sidecar dir> OUT=<output dir> bash repro.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
owner=${OWNER:?owner team id}
links=${LINKS:?directory with the C2 auto_link sidecars}
out=${OUT:?output directory}
meiji=data/tennis_multiview/processed/meiji_4cam
release="$meiji/benchmarks/multiview-v5"
pin=50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7
link_pin=960d652cb89fb554460bf7c252a47a4f9ba894b6d0a2b00e9e66b52b3d1ab5c8
v4="$meiji/benchmarks/multiview-v4"
terminal_gt="$meiji/point_outcome_gt/terminal_cause_gt.v1.json"
py=.venv/bin/python
"$py" -m src.tennis_scene.analytics db upgrade
for boundaries in oracle observed; do
  dir="$out/auto-$boundaries"
  mkdir -p "$dir"
  "$py" -m src.tennis_scene.analytics ingest --mode auto --release-root "$release" \
    --manifest-sha256 "$pin" --clip-boundaries "$boundaries" \
    --match-settings "$here/match-settings.json" \
    --auto-identity-dir "$links" --identity-links-sha256 "$link_pin" \
    --owner-team "$owner" > "$dir/ingest.json"
  run=$(jq -r .ingest_run_id "$dir/ingest.json")
  match=$(jq -r .match_context_id "$dir/ingest.json")
  "$py" -m src.tennis_scene.analytics metrics generate --mode auto --owner-team "$owner" \
    --match-context "$match" --manifest-sha256 "$pin" --identity-manifest-sha256 "$pin" \
    > "$dir/metrics.json"
  "$py" -m src.tennis_scene.analytics.point_outcome evaluate-stored --benchmark "$v4" \
    --projects "$meiji/projects.json" --terminal-gt "$terminal_gt" \
    --ingest-run "$run" --owner-team "$owner" > "$dir/evaluation.json"
done
# Cell comparison: C2 Auto, C3 Auto with C2's placeholder side (team_a_court_side -1),
# C3 Auto with the side above, and the C2 GT statistics.
#   python compare.py <c2 auto> <c3 auto, side -1> <c3 auto> <gt> > comparison.json
#   python summarize.py evaluation-oracle.json evaluation-observed.json comparison.json > metrics.json

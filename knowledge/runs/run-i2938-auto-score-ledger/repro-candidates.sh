#!/usr/bin/env bash
# Run from the candidate implementation checkout with an existing owner team.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
evaluation_script="$SCRIPT_DIR/candidate_evaluation.py"
compare_script="$SCRIPT_DIR/../run-i2937-auto-point-rule-stream/compare.py"
owner=${OWNER:?owner team id}
links=${LINKS:?directory containing the pinned auto_link sidecars}
out=${OUT:?output directory}
boundaries=${BOUNDARIES-oracle}
c3_report=${C3_AUTO_REPORT:?v9 metrics.json from the reviewed C3 run with the same boundaries}
if [[ $boundaries != oracle && $boundaries != observed ]]; then
  printf 'Invalid BOUNDARIES value %s (expected oracle or observed)\n' "$boundaries" >&2
  exit 2
fi
meiji=data/tennis_multiview/processed/meiji_4cam
pin=50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7
link_pin=960d652cb89fb554460bf7c252a47a4f9ba894b6d0a2b00e9e66b52b3d1ab5c8
settings=knowledge/runs/run-i2935-v5-analytics-modes/match-settings.json
py=.venv/bin/python
mkdir -p -- "$out"
git rev-parse HEAD > "$out/implementation-head.txt"

"$py" -m src.tennis_scene.analytics db upgrade
"$py" -m src.tennis_scene.analytics db check
/usr/bin/time -f '%e' -o "$out/ingest-seconds.txt" \
  "$py" -m src.tennis_scene.analytics ingest --mode auto --release-root "$meiji/benchmarks/multiview-v5" \
    --manifest-sha256 "$pin" --clip-boundaries "$boundaries" --match-settings "$settings" \
    --auto-identity-dir "$links" --identity-links-sha256 "$link_pin" --owner-team "$owner" \
    > "$out/ingest.json"
"$py" -m src.tennis_scene.analytics export --owner-team "$owner" \
  --ingest-run "$(jq -er .ingest_run_id "$out/ingest.json")" > "$out/inputs.json"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
/usr/bin/time -f '%e' -o "$out/development-seconds.txt" \
  "$py" "$evaluation_script" development --boundaries "$boundaries" --inputs "$out/inputs.json" \
    --baseline "$SCRIPT_DIR/metrics.json" > "$out/selection.json"
test "$(jq -er .selection "$out/selection.json")" = "$(jq -er .score_reconstruction.observation_policy "$out/ingest.json")"
/usr/bin/time -f '%e' -o "$out/statistics-seconds.txt" \
  "$py" -m src.tennis_scene.analytics metrics generate --mode auto --owner-team "$owner" \
    --match-context "$(jq -er .match_context_id "$out/ingest.json")" --manifest-sha256 "$pin" \
    --identity-manifest-sha256 "$pin" > "$out/statistics.json"
/usr/bin/time -f '%e' -o "$out/evaluation-seconds.txt" \
  "$py" "$evaluation_script" final --boundaries "$boundaries" --inputs "$out/inputs.json" \
    --baseline "$SCRIPT_DIR/metrics.json" --selection "$out/selection.json" \
    --compare-script "$compare_script" \
    --statistics "$out/statistics.json" --baseline-statistics "$c3_report" > "$out/score-candidates.json"

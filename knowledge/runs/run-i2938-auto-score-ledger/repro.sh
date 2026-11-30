#!/usr/bin/env bash
# Run from the C4 implementation checkout with DATABASE_URL and an existing owner team.
set -euo pipefail
record_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
owner=${OWNER:?owner team id}
links=${LINKS:?directory containing the pinned auto_link sidecars}
out=${OUT:?output directory}
c3=${C3_AUTO_REPORT:?C3 oracle metrics.json from run-i2937-auto-point-rule-stream}
meiji=data/tennis_multiview/processed/meiji_4cam
v5="$meiji/benchmarks/multiview-v5"
v5_pin=50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7
v4_pin=8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c
projects_pin=950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0
link_pin=960d652cb89fb554460bf7c252a47a4f9ba894b6d0a2b00e9e66b52b3d1ab5c8
settings=knowledge/runs/run-i2935-v5-analytics-modes/match-settings.json
c3_record=210a1f86cb57d59ffa1eedb3fcbb567da8b1433f
py=.venv/bin/python
mkdir -p -- "$out"
git rev-parse HEAD > "$out/implementation-head.txt"
git show "$c3_record:knowledge/runs/run-i2937-auto-point-rule-stream/compare.py" > "$out/compare.py"

"$py" -m src.tennis_scene.analytics db upgrade
"$py" -m src.tennis_scene.analytics db check
/usr/bin/time -f '%e' -o "$out/ingest-seconds.txt" \
  "$py" -m src.tennis_scene.analytics ingest --mode auto --release-root "$v5" \
  --manifest-sha256 "$v5_pin" --clip-boundaries oracle --match-settings "$settings" \
  --auto-identity-dir "$links" --identity-links-sha256 "$link_pin" \
  --owner-team "$owner" > "$out/ingest.json"
run=$(jq -er .ingest_run_id "$out/ingest.json")
match=$(jq -er .match_context_id "$out/ingest.json")
/usr/bin/time -f '%e' -o "$out/metrics-seconds.txt" \
  "$py" -m src.tennis_scene.analytics metrics generate --mode auto --owner-team "$owner" \
  --match-context "$match" --manifest-sha256 "$v5_pin" --identity-manifest-sha256 "$v5_pin" \
  > "$out/c4-metrics.json"
PYTHONPATH="$PWD:$out${PYTHONPATH:+:$PYTHONPATH}" \
  /usr/bin/time -f '%e' -o "$out/evaluation-seconds.txt" \
  "$py" "$record_dir/evaluate.py" --benchmark "$meiji/benchmarks/multiview-v4" \
  --benchmark-sha256 "$v4_pin" --projects "$meiji/projects.json" --projects-sha256 "$projects_pin" \
  --owner-team "$owner" --ingest-run "$run" --c3-metrics "$c3" --metrics "$out/c4-metrics.json" \
  > "$out/metrics.json"

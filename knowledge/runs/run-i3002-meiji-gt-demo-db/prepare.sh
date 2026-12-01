#!/usr/bin/env bash
# Run from the implementation checkout with a fresh, dedicated PostgreSQL database.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/pins.sh"
meiji="${DATA_ROOT:?}/tennis_multiview/processed/meiji_4cam"
release="$meiji/benchmarks/multiview-v5"
out=${OUT:?}
owner=${OWNER:?}
analytics() { .venv/bin/python -m src.tennis_scene.analytics "$@"; }
timed() { /usr/bin/time -f '%e' -o "$out/$1.seconds" .venv/bin/python -m src.tennis_scene.analytics "${@:2}"; }

mkdir -p "$out"
printf '%s  %s\n' "$checksums" "$release/SHA256SUMS" | sha256sum --check --status
analytics db check > "$out/db-check.txt"
timed ingest ingest --mode gt --release-root "$release" --manifest-sha256 "$manifest" \
  --owner-team "$owner" --data-root "$DATA_ROOT" \
  --projects "$meiji/projects.json" --projects-sha256 "$projects" > "$out/ingest.json"
run=$(jq -er .ingest_run_id "$out/ingest.json")
scope=(--benchmark "$release" --manifest-sha256 "$manifest" --ingest-run "$run" --owner-team "$owner")
for stage in hitter geometry identity; do
  timed "$stage" "$stage" "${scope[@]}" > "$out/$stage.json"
done
timed outcome-gt outcome-gt store "${scope[@]}" \
  --terminal-gt "$meiji/point_outcome_gt/terminal_cause_gt.v1.json" --terminal-gt-sha256 "$terminal_gt" \
  --serve-observations "$meiji/point_outcome_gt/observations_v1/serves.tsv" \
  --serve-observations-sha256 "$serve_observations" > "$out/outcome-gt.json"

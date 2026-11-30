#!/usr/bin/env bash
# Generate both GT policies in the already ingested match context.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/pins.sh"
out=${OUT:?}
owner=${OWNER:?}
match=$(jq -er .match_context_id "$out/ingest.json")
args=(metrics generate --mode gt --owner-team "$owner" --match-context "$match"
  --manifest-sha256 "$manifest" --identity-manifest-sha256 "$manifest"
  --terminal-gt-sha256 "$terminal_gt" --terminal-gt-sources ai_draft,human_reviewed,human_corrected)

.venv/bin/python -m src.tennis_scene.analytics db check > "$out/db-check.txt"
git rev-parse HEAD > "$out/implementation-head"
/usr/bin/time -f '%e' -o "$out/high.seconds" .venv/bin/python -m src.tennis_scene.analytics \
  "${args[@]}" --terminal-gt-min-confidence high > "$out/high.json"
/usr/bin/time -f '%e' -o "$out/max.seconds" .venv/bin/python -m src.tennis_scene.analytics \
  "${args[@]}" --terminal-gt-min-confidence low --terminal-gt-reference-below-high > "$out/max.json"

for report in "$out/high.json" "$out/max.json"; do
  jq -e '.clip_count == 69 and .clips_by_split == {train:47,val:11,test:11} and .input_policy.mode == "gt" and .input_policy.oracle_clip_boundaries and (.input_policy.sources.line_call | index("geometry") != null)' "$report" > /dev/null
done

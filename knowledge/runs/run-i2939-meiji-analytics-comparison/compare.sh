#!/usr/bin/env bash
# Run from the implementation checkout after preparing the four contexts.
set -euo pipefail
out=${OUT:?directory containing the ingest responses}
.venv/bin/python -m src.tennis_scene.analytics.comparison \
  --release-root "${RELEASE_ROOT:?}" --manifest-sha256 "${MANIFEST_SHA256:?}" \
  --match-settings "${MATCH_SETTINGS:?}" --match-settings-sha256 "${MATCH_SETTINGS_SHA256:?}" \
  --hitter-reference "${HITTER_REFERENCE:?}" --hitter-reference-sha256 "${HITTER_REFERENCE_SHA256:?}" \
  --terminal-gt-sha256 "${TERMINAL_GT_SHA256:?}" --owner-team "${OWNER:?}" \
  --gt-context "$(jq -er .match_context_id "$out/gt-ingest.json")" \
  --hybrid-context "$(jq -er .match_context_id "$out/hybrid-ingest.json")" \
  --auto-context "$(jq -er .match_context_id "$out/auto-ingest.json")" \
  --observed-context "$(jq -er .match_context_id "$out/auto-observed-ingest.json")" "$@"

#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
: "${DATA_ROOT:?Set DATA_ROOT to the directory containing tennis_multiview}" \
  "${C16_PLAYER:?Set C16_PLAYER to the pinned match-default.json}" \
  "${OUT:?Set OUT to a directory for the build receipts}"
meiji="$DATA_ROOT/tennis_multiview/processed/meiji_4cam"
release="$meiji/benchmarks/multiview-v6"
gt="$meiji/point_outcome_gt/terminal_cause_gt.v2.json"
serves="$meiji/point_outcome_gt/observations_v1/serves.tsv"
test -r "$release/manifest.json"
test -r "$C16_PLAYER"
test -r "$gt"

read -r manifest links observations projects terminal_gt visual_serves < <(.venv/bin/python - <<'PY'
from src.tennis_scene.analytics.ingest.score_adapter import MEIJI_PROJECTS_SHA256
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    MEIJI_SERVE_OBSERVATIONS_SHA256,
    TERMINAL_GT_V2_SHA256,
)
from src.tennis_scene.analytics.point_outcome.sequence.meiji import V6_IDENTITY_LINKS, V6_MANIFEST
from src.tennis_scene.analytics.point_outcome.sequence.projection import PLAYER_PINS

print(V6_MANIFEST, V6_IDENTITY_LINKS, PLAYER_PINS["match_default"],
      MEIJI_PROJECTS_SHA256, TERMINAL_GT_V2_SHA256, MEIJI_SERVE_OBSERVATIONS_SHA256)
PY
)
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/implementation-head"

run() {
  local name=$1
  shift
  /usr/bin/time -f '%e' -o "$OUT/$name.seconds" \
    .venv/bin/python -m src.tennis_scene.analytics "$@" > "$OUT/$name.json"
}

db_port="${TENNIS_WEB_DB_PORT:-55438}"
if [[ -n ${TENNIS_WEB_DB_CONTAINER:-} ]]; then
  : "${TENNIS_WEB_DB_PORT:?Set TENNIS_WEB_DB_PORT to the published PostgreSQL port}"
  if [[ $(docker port "$TENNIS_WEB_DB_CONTAINER" 5432/tcp) != "127.0.0.1:$db_port" ]]; then
    printf '%s\n' 'The selected PostgreSQL container must publish 5432/tcp on the specified loopback port.' >&2
    exit 1
  fi
  postgres=(docker exec -i "$TENNIS_WEB_DB_CONTAINER")
else
  compose=(docker compose --project-name "${TENNIS_WEB_DB_PROJECT:-tennis-web-dev}" --file src/tennis_web/deployment/compose.yaml)
  "${compose[@]}" up -d --wait
  postgres=("${compose[@]}" exec -T postgres)
fi
export DATABASE_URL="postgresql+psycopg://tennis_web_builder:tennis_web_builder@127.0.0.1:$db_port/tennis_web_dev"
psql=("${postgres[@]}" psql -X -v ON_ERROR_STOP=1 -U tennis_web_builder -d tennis_web_dev)
if [[ $("${psql[@]}" -Atq -c "SELECT to_regclass('public.ingest_runs') IS NOT NULL") == t ]] &&
  [[ $("${psql[@]}" -Atq -v manifest="$manifest" <<'SQL'
SELECT count(*) FROM ingest_runs
WHERE v4_manifest_sha256 IS DISTINCT FROM :'manifest'
    OR summary_json->>'sequence_rules' IS DISTINCT FROM 'bounded_single_point'
    OR summary_json->>'identity_condition' IS DISTINCT FROM 'match_default'
    OR summary_json->>'terminal_mode' IS DISTINCT FROM 'unconstrained'
    OR summary_json ? 'comparison_estimator';
SQL
) != 0 ]]; then
  printf '%s\n' 'Select an empty Web DB project and port to rebuild the reviewed V6 match.' >&2
  exit 1
fi
"${psql[@]}" -q -f - <src/tennis_web/deployment/init-reader.sql
run upgrade db upgrade
run schema db check
OWNER=$("${psql[@]}" -Atq <<'SQL'
INSERT INTO organizations (slug, name) VALUES ('tennis-web-dev', 'Tennis Web Development')
    ON CONFLICT (slug) DO NOTHING;
INSERT INTO teams (organization_id, slug, name)
    SELECT id, 'meiji-v6', 'Meiji V6' FROM organizations WHERE slug = 'tennis-web-dev'
    ON CONFLICT (organization_id, slug) DO NOTHING;
SELECT teams.id FROM teams JOIN organizations ON teams.organization_id = organizations.id
    WHERE organizations.slug = 'tennis-web-dev' AND teams.slug = 'meiji-v6';
SQL
)
run ingest ingest --mode annotated_sequence --owner-team "$OWNER" \
  --release-root "$release" --manifest-sha256 "$manifest" --clip-boundaries observed \
  --sequence-terminal-mode unconstrained --sequence-rules bounded_single_point \
  --sequence-identity match_default --sequence-player-observations "$C16_PLAYER" \
  --sequence-player-observations-sha256 "$observations"
scope=(--owner-team "$OWNER" --benchmark "$release" --manifest-sha256 "$manifest"
  --ingest-run "$(jq -er .ingest_run_id "$OUT/ingest.json")")
run hitter hitter "${scope[@]}"
run geometry geometry "${scope[@]}"
run identity identity "${scope[@]}" \
  --auto-identity-dir "$meiji/benchmarks/multiview-v6-identity/$manifest/match_default" \
  --identity-links-sha256 "$links"
run outcome-gt outcome-gt store "${scope[@]}" \
  --terminal-gt "$gt" --terminal-gt-sha256 "$terminal_gt" \
  --serve-observations "$serves" --serve-observations-sha256 "$visual_serves" \
  --projects "$meiji/projects.json" --projects-sha256 "$projects" --data-root "$DATA_ROOT"
match=(--owner-team "$OWNER" --match-context "$(jq -er .match_context_id "$OUT/ingest.json")"
  --manifest-sha256 "$manifest")
reviewed_gt=(--terminal-gt-sha256 "$terminal_gt" --terminal-gt-sources human_reviewed,human_corrected
  --terminal-gt-min-confidence high)
run positioning positioning --benchmark "$release" "${match[@]}" "${reviewed_gt[@]}"
run statistics metrics generate --mode reviewed_sequence "${match[@]}" \
  --identity-manifest-sha256 "$manifest" "${reviewed_gt[@]}"
jq -e '.mode == "reviewed_sequence" and .clip_count == 69 and .clips_by_split == {train:47,val:11,test:11}
  and (.point_outcomes | length) == 69
  and ([.point_outcomes[] | select(.winner_source == "projects_json" and .winner_team != null)] | length) == 69
  and ([.point_outcomes[] | select(.terminal_cause_source == "outcome_gt" and .terminal_cause != null)] | length) == 26' \
  "$OUT/statistics.json" > /dev/null
jq '{clip_count, mode, statistics_version, snapshot_count: (.metric_snapshots | length)}' "$OUT/statistics.json"

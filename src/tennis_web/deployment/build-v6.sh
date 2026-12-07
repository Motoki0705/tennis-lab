#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
case "$*" in
  '') phase=statistics ;;
  --prepare) phase=prepare ;;
  *) printf '%s\n' 'Usage: build-v6.sh [--prepare]' >&2; exit 2 ;;
esac
: "${DATA_ROOT:?Set DATA_ROOT to the directory containing tennis_multiview}" \
  "${C16_PLAYER:?Set C16_PLAYER to the pinned match-default.json}" \
  "${OUT:?Set OUT to a directory for the build receipts}" \
  "${TENNIS_WEB_DB_CONTAINER:?Set TENNIS_WEB_DB_CONTAINER to a dedicated PostgreSQL container}" \
  "${TENNIS_WEB_DB_OWNER:?Set TENNIS_WEB_DB_OWNER to the dedicated database owner label value}" \
  "${TENNIS_WEB_DB_VOLUME:?Set TENNIS_WEB_DB_VOLUME to the dedicated PostgreSQL volume}" \
  "${TENNIS_WEB_DB_PORT:?Set TENNIS_WEB_DB_PORT to the dedicated loopback port}"

if [[ $phase == statistics ]]; then
  : "${V6_FACT_POLICY:?Set V6_FACT_POLICY to the audited reviewed_sequence fact policy}"
  policy_sha=$(.venv/bin/python - "$V6_FACT_POLICY" <<'PY'
import sys
from pathlib import Path

from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE

policy = FactPolicy.load(Path(sys.argv[1]).read_bytes())
if policy.statistics_mode != REVIEWED_SEQUENCE:
    raise SystemExit("The V6 build requires a reviewed_sequence fact policy")
print(policy.sha256)
PY
)
fi

case "$TENNIS_WEB_DB_CONTAINER" in
  tennis-web-dev|tennis-web-dev-*|tennis-lab-3523-pg|tennis-lab-3523-pg-*)
    printf '%s\n' 'The V6 build requires a dedicated database. Shared databases are refused.' >&2
    exit 1
    ;;
esac
owner_label='org.tennis-lab.tennis-web.v6-owner'
if ! container_id=$(docker container inspect "$TENNIS_WEB_DB_CONTAINER" | jq -er \
  --arg name "/$TENNIS_WEB_DB_CONTAINER" --arg volume "$TENNIS_WEB_DB_VOLUME" \
  --arg port "$TENNIS_WEB_DB_PORT" --arg label "$owner_label" --arg owner "$TENNIS_WEB_DB_OWNER" '
  .[0] | select(.Name == $name and .State.Running
    and .Config.Labels[$label] == $owner
    and .Config.Labels["com.docker.compose.project"] != "tennis-web-dev"
    and .NetworkSettings.Ports["5432/tcp"] == [{HostIp:"127.0.0.1", HostPort:$port}]
    and [.Mounts[] | select(.Destination == "/var/lib/postgresql/data") | {Type, Name, RW}]
      == [{Type:"volume", Name:$volume, RW:true}]) | .Id
'); then
  printf '%s\n' 'The PostgreSQL container, owner label, data volume or loopback port does not match.' >&2
  exit 1
fi
if ! docker volume inspect "$TENNIS_WEB_DB_VOLUME" | jq -e \
  --arg label "$owner_label" --arg owner "$TENNIS_WEB_DB_OWNER" '.[0].Labels[$label] == $owner' >/dev/null; then
  printf '%s\n' 'The PostgreSQL data volume must have the same dedicated owner label.' >&2
  exit 1
fi

meiji="$DATA_ROOT/tennis_multiview/processed/meiji_4cam"
release="$meiji/benchmarks/multiview-v6"
gt="$meiji/point_outcome_gt/terminal_cause_gt.v2.json"
serves="$meiji/point_outcome_gt/observations_v1/serves.tsv"
test -r "$release/manifest.json"
test -r "$C16_PLAYER"
test -r "$gt"

read -r manifest links observations annotation terminal_gt visual_serves < <(.venv/bin/python - <<'PY'
from src.tennis_scene.analytics.ingest.published_clip import MATCH_ANNOTATION_SHA256
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    MEIJI_SERVE_OBSERVATIONS_SHA256,
    TERMINAL_GT_V2_SHA256,
)
from src.tennis_scene.analytics.point_outcome.sequence.meiji import V6_IDENTITY_LINKS, V6_MANIFEST
from src.tennis_scene.analytics.point_outcome.sequence.projection import PLAYER_PINS

print(V6_MANIFEST, V6_IDENTITY_LINKS, PLAYER_PINS["match_default"],
      MATCH_ANNOTATION_SHA256, TERMINAL_GT_V2_SHA256, MEIJI_SERVE_OBSERVATIONS_SHA256)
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

export DATABASE_URL="postgresql+psycopg://tennis_web_builder:tennis_web_builder@127.0.0.1:$TENNIS_WEB_DB_PORT/tennis_web_dev"
psql=(docker exec -i "$container_id" psql -X -v ON_ERROR_STOP=1 -U tennis_web_builder -d tennis_web_dev)
container_cluster=$("${psql[@]}" -Atqc 'SELECT system_identifier FROM pg_control_system()')
loopback_cluster=$(.venv/bin/python - <<'PY'
from src.tennis_scene.analytics.db.connection import analytics_engine

engine = analytics_engine()
try:
    with engine.connect() as connection:
        print(connection.exec_driver_sql("SELECT system_identifier FROM pg_control_system()").scalar_one())
finally:
    engine.dispose()
PY
)
if [[ -z $container_cluster || $container_cluster != "$loopback_cluster" ]]; then
  printf '%s\n' 'The loopback PostgreSQL connection differs from the dedicated container.' >&2
  exit 1
fi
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
  --match-directory "$DATA_ROOT/tennis_multiview/matches/match_001" --annotation-sha256 "$annotation" --data-root "$DATA_ROOT"
match=(--owner-team "$OWNER" --match-context "$(jq -er .match_context_id "$OUT/ingest.json")"
  --manifest-sha256 "$manifest")
reviewed_gt=(--terminal-gt-sha256 "$terminal_gt" --terminal-gt-sources human_reviewed,human_corrected
  --terminal-gt-min-confidence high)
run positioning positioning --benchmark "$release" "${match[@]}" "${reviewed_gt[@]}"
jq -e '.coverage.rows == 1580 and (.by_phase | map_values(.rows))
  == {serve_contact:360, shot_contact:944, point_end:276}' "$OUT/positioning.json" > /dev/null || {
  printf '%s\n' 'The fixed V6 build must save 1,580 position rows with the expected counts by phase.' >&2
  exit 1
}
if [[ $phase == prepare ]]; then
  jq --argjson owner "$OWNER" '{owner_team_id: $owner, match_context_id, ingest_run_id}' \
    "$OUT/ingest.json" | tee "$OUT/prepared-scope.json"
  exit 0
fi
run statistics metrics generate --mode reviewed_sequence "${match[@]}" \
  --identity-manifest-sha256 "$manifest" "${reviewed_gt[@]}" --fact-policy "$V6_FACT_POLICY"
jq -e --arg policy_sha "$policy_sha" '.mode == "reviewed_sequence" and .fact_policy_sha256 == $policy_sha
  and .clip_count == 69 and .clips_by_split == {train:47,val:11,test:11}
  and (.point_outcomes | length) == 69
  and ([.point_outcomes[] | select(.winner_source == "projects_json" and .winner_team != null)] | length) == 69
  and ([.point_outcomes[] | select(.terminal_cause_source == "outcome_gt" and .terminal_cause != null)] | length) == 26
  and ([.metric_snapshots[] | select(.metric_id == "position.zone_share" and .subject_type == "team")] | length) == 36
  and ([.metric_snapshots[] | select(.metric_id == "position.zone_share" and .subject_type == "player")] | length) == 72' \
  "$OUT/statistics.json" > /dev/null
jq '{clip_count, mode, statistics_version, snapshot_count: (.metric_snapshots | length)}' "$OUT/statistics.json"

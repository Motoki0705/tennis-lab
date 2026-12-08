#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || (${2:-} != "" && ${2:-} != --prepare) ]]; then
  printf '%s\n' 'Usage: build-match.sh MATCH_DIRECTORY [--prepare]' >&2
  exit 2
fi
match_directory=$(realpath --no-symlinks "$1")
phase=${2:-statistics}
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
:   "${OUT:?Set OUT to a directory for the build receipts}" \
  "${TENNIS_WEB_DB_CONTAINER:?Set TENNIS_WEB_DB_CONTAINER to a dedicated PostgreSQL container}" \
  "${TENNIS_WEB_DB_OWNER:?Set TENNIS_WEB_DB_OWNER to the dedicated database owner label value}" \
  "${TENNIS_WEB_DB_VOLUME:?Set TENNIS_WEB_DB_VOLUME to the dedicated PostgreSQL volume}" \
  "${TENNIS_WEB_DB_PORT:?Set TENNIS_WEB_DB_PORT to the dedicated loopback port}"
match_directory=$(realpath --no-symlinks --relative-to="$PWD" "$match_directory")
OUT=$(realpath --no-symlinks --relative-to="$PWD" -m "$OUT")

if [[ $phase == statistics ]]; then
  : "${FACT_POLICY:?Set FACT_POLICY to the audited reviewed_sequence fact policy}"
  FACT_POLICY=$(realpath --no-symlinks --relative-to="$PWD" "$FACT_POLICY")
  policy_sha=$(.venv/bin/python - "$FACT_POLICY" <<'PY'
import sys
from pathlib import Path

from src.tennis_scene.analytics.facts.policy import FactPolicy
from src.tennis_scene.analytics.metrics import REVIEWED_SEQUENCE

policy = FactPolicy.load(Path(sys.argv[1]).read_bytes())
if policy.statistics_mode != REVIEWED_SEQUENCE:
    raise SystemExit("The match build requires a reviewed_sequence fact policy")
print(policy.sha256)
PY
)
fi

case "$TENNIS_WEB_DB_CONTAINER" in
  tennis-web-dev|tennis-web-dev-*|tennis-lab-3523-pg|tennis-lab-3523-pg-*)
    printf '%s\n' 'The match build requires a dedicated database. Shared databases are refused.' >&2
    exit 1
    ;;
esac
owner_label='org.tennis-lab.tennis-web.owner'
if ! container_id=$(docker container inspect "${TENNIS_WEB_DB_CONTAINER_ID:-$TENNIS_WEB_DB_CONTAINER}" | jq -er \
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

read -r match_id manifest clip_count < <(.venv/bin/python - "$match_directory" <<'PYCODE'
import sys
from pathlib import Path

from src.tennis_scene.match_manifest import read_match_inventory

inventory = read_match_inventory(Path(sys.argv[1]))
print(inventory.layout.match_id, inventory.manifest_sha256, len(inventory.clips))
PYCODE
)
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/implementation-head"

run() {
  local name=$1
  shift
  printf '%q ' .venv/bin/python -m src.tennis_scene.analytics "$@" >> "$OUT/commands.sh"
  printf '\n' >> "$OUT/commands.sh"
  /usr/bin/time -f '%e' -o "$OUT/$name.seconds" \
    .venv/bin/python -m src.tennis_scene.analytics "$@" > "$OUT/$name.json"
}

: > "$OUT/commands.sh"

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
has_ingest_table=$("${psql[@]}" -Atq -c "SELECT to_regclass('public.ingest_runs') IS NOT NULL")
populated=f
if [[ "$has_ingest_table" == t ]]; then
  populated=$("${psql[@]}" -Atq -c "SELECT EXISTS (SELECT 1 FROM ingest_runs)")
fi
if [[ "$populated" == t ]]; then
  # The sequence pins are available before the ingest column is renamed.
  mismatched_runs=$("${psql[@]}" -Atq -v manifest="$manifest" <<'SQL'
SELECT count(*) FROM ingest_runs AS ingest
WHERE ingest.summary_json->>'sequence_rules' IS DISTINCT FROM 'bounded_single_point'
    OR ingest.summary_json->>'identity_condition' IS DISTINCT FROM 'match_default'
    OR ingest.summary_json->>'terminal_mode' IS DISTINCT FROM 'unconstrained'
    OR ingest.summary_json ? 'comparison_estimator'
    OR NOT EXISTS (
      SELECT 1 FROM match_contexts AS match
      JOIN match_sequence_runs AS sequence
        ON sequence.match_context_id = match.id AND sequence.owner_team_id = match.owner_team_id
      WHERE match.ingest_run_id = ingest.id AND match.owner_team_id = ingest.owner_team_id
        AND sequence.input_pins->>'reconstruction_manifest_sha256' = :'manifest'
    );
SQL
)
  if [[ "$mismatched_runs" != 0 ]]; then
    printf '%s\n' 'Select an empty Web DB project and port for the selected match.' >&2
    exit 1
  fi
fi
"${psql[@]}" -q -f - <src/tennis_web/deployment/init-reader.sql
run upgrade db upgrade
run schema db check
OWNER=$("${psql[@]}" -Atq -v match_id="$match_id" <<'SQL'
INSERT INTO organizations (slug, name) VALUES ('tennis-web-dev', 'Tennis Web Development')
    ON CONFLICT (slug) DO NOTHING;
INSERT INTO teams (organization_id, slug, name)
    SELECT id, :'match_id', :'match_id' FROM organizations WHERE slug = 'tennis-web-dev'
    ON CONFLICT (organization_id, slug) DO NOTHING;
SELECT teams.id FROM teams JOIN organizations ON teams.organization_id = organizations.id
    WHERE organizations.slug = 'tennis-web-dev' AND teams.slug = :'match_id';
SQL
)
run ingest ingest --mode annotated_sequence --owner-team "$OWNER" \
  --match-directory "$match_directory" --manifest-sha256 "$manifest" --clip-boundaries observed \
  --sequence-terminal-mode unconstrained --sequence-rules bounded_single_point \
  --sequence-identity match_default --sequence-player-output "$OUT/player-observations.json"
scope=(--owner-team "$OWNER" --match-directory "$match_directory" --manifest-sha256 "$manifest"
  --ingest-run "$(jq -er .ingest_run_id "$OUT/ingest.json")")
run hitter hitter "${scope[@]}"
run geometry geometry "${scope[@]}"
run identity identity "${scope[@]}"
run outcome-gt outcome-gt store "${scope[@]}"
terminal_gt=$(jq -er .gt_sha256 "$OUT/outcome-gt.json")
match=(--owner-team "$OWNER" --match-context "$(jq -er .match_context_id "$OUT/ingest.json")"
  --manifest-sha256 "$manifest")
reviewed_gt=(--terminal-gt-sha256 "$terminal_gt" --terminal-gt-sources human_reviewed,human_corrected
  --terminal-gt-min-confidence high)
run positioning positioning --match-directory "$match_directory" "${match[@]}" "${reviewed_gt[@]}"
if [[ $phase == --prepare ]]; then
  jq --argjson owner "$OWNER" '{owner_team_id: $owner, match_context_id, ingest_run_id}' \
    "$OUT/ingest.json" | tee "$OUT/prepared-scope.json"
  exit 0
fi
run statistics metrics generate --mode reviewed_sequence "${match[@]}" \
  --identity-manifest-sha256 "$manifest" "${reviewed_gt[@]}" --fact-policy "$FACT_POLICY"
jq -e --arg policy_sha "$policy_sha" --argjson clips "$clip_count" '.mode == "reviewed_sequence"
  and .fact_policy_sha256 == $policy_sha and .clip_count == $clips
  and (.point_outcomes | length) == $clips' "$OUT/statistics.json" >/dev/null
jq '{clip_count, mode, statistics_version, snapshot_count: (.metric_snapshots | length)}' "$OUT/statistics.json"

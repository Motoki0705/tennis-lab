#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 3 ]]; then
  printf '%s\n' 'Usage: snapshot_web.sh CONTROL_CHECKOUT MATCH_DIRECTORY EVIDENCE_DIRECTORY' >&2
  exit 2
fi
checkout=$(realpath -e -- "$1")
match=$(realpath -e -- "$2")
OUT=$(realpath -m -- "$3")
cd -- "$checkout"
[[ $(git rev-parse HEAD) == 259f5a4fffcb65d1ecedfbc5f70446b4c9176ad4 ]]
git diff --quiet HEAD
[[ $(stat -c %d "$(dirname "$OUT")") != "$(stat -c %d "$match")" ]]
mkdir -m 700 -- "$OUT"
export OUT PYTHONPATH="$checkout${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1

pgdata=$(mktemp -d "$OUT/postgres.XXXXXXXX")
export TENNIS_WEB_DB_OWNER="issue3992-${pgdata##*.}"
export TENNIS_WEB_DB_CONTAINER="tennis-web-$TENNIS_WEB_DB_OWNER"
export TENNIS_WEB_DB_VOLUME="$TENNIS_WEB_DB_CONTAINER-data"
owner_label="org.tennis-lab.tennis-web.owner=$TENNIS_WEB_DB_OWNER"
container_created=0
volume_created=0
cleanup() {
  status=$?
  if (( container_created )); then
    if (( status != 0 )); then
      docker logs "$TENNIS_WEB_DB_CONTAINER" > "$OUT/postgres.log" 2>&1 || true
    fi
    docker rm -f "$TENNIS_WEB_DB_CONTAINER" >/dev/null || status=1
  fi
  if (( volume_created )); then
    docker volume rm "$TENNIS_WEB_DB_VOLUME" >/dev/null || status=1
  fi
  if (( status == 0 )); then
    printf '%s\n' 'Dedicated PostgreSQL container and volume removed.' > "$OUT/cleanup.txt"
  fi
  rm -r -- "$pgdata"
  exit "$status"
}
trap cleanup EXIT

docker volume create --label "$owner_label" --opt type=none --opt o=bind --opt "device=$pgdata" \
  "$TENNIS_WEB_DB_VOLUME" > "$OUT/volume"
volume_created=1
docker create --name "$TENNIS_WEB_DB_CONTAINER" --network bridge \
  --user "$(id -u):$(id -g)" --log-driver local --log-opt max-size=5m --label "$owner_label" --publish '127.0.0.1::5432' \
  --mount "type=volume,source=$TENNIS_WEB_DB_VOLUME,target=/var/lib/postgresql/data,volume-nocopy" \
  --env POSTGRES_DB=tennis_web_dev --env POSTGRES_USER=tennis_web_builder \
  --env POSTGRES_PASSWORD=tennis_web_builder postgres:17 > "$OUT/container"
container_created=1
docker start "$TENNIS_WEB_DB_CONTAINER" >/dev/null
timeout 180 docker exec "$TENNIS_WEB_DB_CONTAINER" sh -c '
  until pg_isready -h 127.0.0.1 -U tennis_web_builder -d tennis_web_dev >/dev/null; do sleep 1; done
'
export TENNIS_WEB_DB_PORT
TENNIS_WEB_DB_PORT=$(docker port "$TENNIS_WEB_DB_CONTAINER" 5432/tcp | cut -d: -f2)

bash src/tennis_web/deployment/build-match.sh "$match" --prepare > "$OUT/build.stdout" 2> "$OUT/build.stderr"
export DATABASE_URL="postgresql+psycopg://tennis_web_builder:tennis_web_builder@127.0.0.1:$TENNIS_WEB_DB_PORT/tennis_web_dev"
read -r owner context < <(jq -er '[.owner_team_id, .match_context_id] | @tsv' "$OUT/prepared-scope.json")
manifest=$(jq -er .release_manifest_sha256 "$OUT/outcome-gt.json")
terminal_gt=$(jq -er .gt_sha256 "$OUT/outcome-gt.json")
.venv/bin/python -m src.tennis_scene.analytics metrics generate \
  --mode reviewed_sequence --owner-team "$owner" --match-context "$context" \
  --manifest-sha256 "$manifest" --identity-manifest-sha256 "$manifest" \
  --terminal-gt-sha256 "$terminal_gt" --terminal-gt-sources human_reviewed,human_corrected \
  --terminal-gt-min-confidence high > "$OUT/statistics.json" 2>> "$OUT/build.stderr"
export TENNIS_WEB_ADMIN_DATABASE_URL="$DATABASE_URL" TENNIS_WEB_C16_DIR="$OUT/players"
mkdir "$TENNIS_WEB_C16_DIR" "$OUT/tables"
read -r player_sha _ < <(sha256sum "$OUT/player-observations.json")
cp -- "$OUT/player-observations.json" "$TENNIS_WEB_C16_DIR/$player_sha.json"
admin=(.venv/bin/python -m src.tennis_web.backend.admin)
"${admin[@]}" db upgrade > "$OUT/web-schema.json" 2>> "$OUT/build.stderr"
"${admin[@]}" publish-match-list > "$OUT/publish-match-list.json" 2>> "$OUT/build.stderr"

psql=(docker exec "$TENNIS_WEB_DB_CONTAINER" psql -X -v ON_ERROR_STOP=1 -U tennis_web_builder -d tennis_web_dev)
"${psql[@]}" -AtF $'\t' -c "SELECT schemaname, tablename FROM pg_tables WHERE schemaname IN ('public', 'tennis_web') ORDER BY 1, 2" > "$OUT/tables.tsv"
printf 'table\trows\n' > "$OUT/table-counts.tsv"
while IFS=$'\t' read -r schema table; do
  [[ $schema =~ ^[a-z_]+$ && $table =~ ^[a-z0-9_]+$ ]]
  relation="\"$schema\".\"$table\""
  "${psql[@]}" -c "\\copy (SELECT to_jsonb(row) FROM $relation AS row ORDER BY to_jsonb(row)::text COLLATE \"C\") TO STDOUT WITH CSV" \
    > "$OUT/tables/$schema.$table.csv"
  count=$("${psql[@]}" -Atc "SELECT count(*) FROM $relation")
  [[ $count =~ ^[0-9]+$ ]]
  printf '%s\t%s\n' "$schema.$table" "$count" >> "$OUT/table-counts.tsv"
done < "$OUT/tables.tsv"
tables=$(wc -l < "$OUT/tables.tsv")
[[ $tables -gt 0 && $(wc -l < "$OUT/table-counts.tsv") -eq $(( tables + 1 )) ]]

.venv/bin/python knowledge/runs/run-i3784-match-scene-store/verify_web_api.py "$OUT/statistics.json" "$match" \
  > "$OUT/verify-api.json" 2>> "$OUT/build.stderr"
jq '{statistics_version, clips:.clip_count, cells:(.metric_snapshots|length)}' "$OUT/statistics.json"
printf '%s tables saved.\n' "$tables"

#!/usr/bin/env bash
set -euo pipefail
umask 077

base=224c2fbd1ad622216d2773f963e8182a0fff0cfb
test "$(git rev-parse HEAD)" = "$base"
git diff --quiet "$base" -- src uv.lock
: "${DATA_ROOT:?}" "${C16_PLAYER:?}" "${OUT:?}" "${TENNIS_WEB_DB_CONTAINER:?}" \
  "${TENNIS_WEB_DB_OWNER:?}" "${TENNIS_WEB_DB_VOLUME:?}" "${TENNIS_WEB_DB_PORT:?}"
test "$TENNIS_WEB_DB_CONTAINER" = "tennis-web-3782-baseline-${TENNIS_WEB_DB_OWNER}"
test "$TENNIS_WEB_DB_VOLUME" = "${TENNIS_WEB_DB_CONTAINER}-pgdata"
printf '1f2f92dcf814bd502f10b1f1673e48fd9d2d9e282fe02bfb2160837af66ceff4  %s\n' "$C16_PLAYER" | sha256sum --check --status
mkdir -p -- "$(dirname -- "$OUT")"
mkdir -- "$OUT"
printf '%s\n' "$base" > "$OUT/source-head"
cp -- "$C16_PLAYER" "$OUT/match-default.json"
export C16_PLAYER="$OUT/match-default.json"
label="org.tennis-lab.tennis-web.v6-owner=$TENNIS_WEB_DB_OWNER"

docker volume create --label "$label" "$TENNIS_WEB_DB_VOLUME" > "$OUT/volume"
docker run --detach --rm --name "$TENNIS_WEB_DB_CONTAINER" --network bridge \
  --label "$label" --publish "127.0.0.1:$TENNIS_WEB_DB_PORT:5432" \
  --mount "type=volume,source=$TENNIS_WEB_DB_VOLUME,target=/var/lib/postgresql/data" \
  --env POSTGRES_DB=tennis_web_dev --env POSTGRES_USER=tennis_web_builder \
  --env POSTGRES_PASSWORD=tennis_web_builder postgres:17 > "$OUT/container"
trap 'docker stop "$TENNIS_WEB_DB_CONTAINER" > /dev/null' EXIT
# PostgreSQL first starts a temporary server on the Unix socket. Probe TCP to
# wait for the final, published server without connecting to another DB.
timeout 45 docker exec "$TENNIS_WEB_DB_CONTAINER" bash -c '
  until pg_isready -h 127.0.0.1 -U tennis_web_builder -d tennis_web_dev >/dev/null; do
    sleep 1
  done
'

status=0
bash src/tennis_web/deployment/build-v6.sh > "$OUT/build.stdout" 2> "$OUT/build.stderr" || status=$?
printf '%s\n' "$status" > "$OUT/build.exit"
if (( status != 0 )); then
  printf 'build-v6.sh exited %s. See the private build log.\n' "$status" >&2
  exit "$status"
fi

export TENNIS_WEB_ADMIN_DATABASE_URL="postgresql+psycopg://tennis_web_builder:tennis_web_builder@127.0.0.1:$TENNIS_WEB_DB_PORT/tennis_web_dev"
export TENNIS_WEB_C16_DIR="$OUT/c16"
mkdir "$TENNIS_WEB_C16_DIR"
ln -s ../match-default.json "$TENNIS_WEB_C16_DIR/1f2f92dcf814bd502f10b1f1673e48fd9d2d9e282fe02bfb2160837af66ceff4.json"
admin=(.venv/bin/python -m src.tennis_web.backend.admin)
"${admin[@]}" db upgrade > "$OUT/web-schema.json" 2>> "$OUT/build.stderr"
"${admin[@]}" publish-match-list > "$OUT/publish-match-list.json" 2>> "$OUT/build.stderr"

mkdir "$OUT/tables"
psql=(docker exec -i "$TENNIS_WEB_DB_CONTAINER" psql -X -v ON_ERROR_STOP=1 -U tennis_web_builder -d tennis_web_dev)
tables=(
  match_contexts published_match_summaries clips points
  ball_events serve_attempts shot_hitter_estimates shot_geometry_features
  player_identity_maps team_pair_assignments player_position_samples
  point_outcome_gt_labels point_score_predictions metric_snapshots
)
printf 'table\trows\n' > "$OUT/table-counts.tsv"
for table in "${tables[@]}"; do
  "${psql[@]}" -c "\\copy (SELECT * FROM public.$table AS r ORDER BY row_to_json(r)::text COLLATE \"C\") TO STDOUT WITH CSV HEADER" \
    > "$OUT/tables/$table.csv"
  printf '%s\t%s\n' "$table" "$("${psql[@]}" -Atc "SELECT count(*) FROM public.$table")" >> "$OUT/table-counts.tsv"
done

(
  cd "$OUT"
  sha256sum implementation-head match-default.json statistics.json table-counts.tsv tables/*.csv > SHA256SUMS
  sha256sum --check --status SHA256SUMS
)
cat "$OUT/build.stdout" "$OUT/table-counts.tsv"

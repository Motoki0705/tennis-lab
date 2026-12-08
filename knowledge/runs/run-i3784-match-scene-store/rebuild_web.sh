#!/usr/bin/env bash
set -euo pipefail
umask 077

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
checkout=$(realpath -e -- "$1")
match_directory=$(realpath -e -- "$2")
evidence=$(realpath -m -- "$3")
policy=$4
if [[ $policy != --no-fact-policy ]]; then
  export FACT_POLICY
  FACT_POLICY=$(realpath -e -- "$policy")
fi
baseline_player=${5:-}
if [[ -n $baseline_player ]]; then
  baseline_player=$(realpath -e -- "$baseline_player")
fi
mkdir -p -- "$evidence"
export OUT
OUT=$(mktemp -d "$evidence/build.XXXXXXXX")
printf 'Evidence directory %s\n' "${OUT##*/}"
cd -- "$checkout"
export PYTHONPATH="$checkout${PYTHONPATH:+:$PYTHONPATH}"
export TENNIS_WEB_DB_OWNER="store-3784-${OUT##*.}-$$"
export TENNIS_WEB_DB_CONTAINER="tennis-web-$TENNIS_WEB_DB_OWNER"
export TENNIS_WEB_DB_VOLUME="$TENNIS_WEB_DB_CONTAINER-pgdata"
if [[ -n $baseline_player ]]; then
  label="org.tennis-lab.tennis-web.v6-owner=$TENNIS_WEB_DB_OWNER"
  export DATA_ROOT="$PWD/data"
  export C16_PLAYER="$baseline_player"
  if [[ $policy != --no-fact-policy ]]; then
    export V6_FACT_POLICY="$FACT_POLICY"
  fi
  builder=(bash src/tennis_web/deployment/build-v6.sh)
  player_file="$C16_PLAYER"
else
  label="org.tennis-lab.tennis-web.owner=$TENNIS_WEB_DB_OWNER"
  builder=(bash src/tennis_web/deployment/build-match.sh "$match_directory")
  player_file="$OUT/player-observations.json"
fi
if [[ $policy == --no-fact-policy ]]; then
  builder+=(--prepare)
fi

docker volume create --label "$label" "$TENNIS_WEB_DB_VOLUME" > "$OUT/volume"
trap 'docker stop "$TENNIS_WEB_DB_CONTAINER" >/dev/null 2>&1 || true; docker volume rm "$TENNIS_WEB_DB_VOLUME" >/dev/null 2>&1 || true' EXIT
docker run --detach --rm --name "$TENNIS_WEB_DB_CONTAINER" --network bridge   --label "$label" --publish '127.0.0.1::5432'   --mount "type=volume,source=$TENNIS_WEB_DB_VOLUME,target=/var/lib/postgresql/data"   --env POSTGRES_DB=tennis_web_dev --env POSTGRES_USER=tennis_web_builder   --env POSTGRES_PASSWORD=tennis_web_builder postgres:17 > "$OUT/container"
export TENNIS_WEB_DB_PORT
TENNIS_WEB_DB_PORT=$(docker port "$TENNIS_WEB_DB_CONTAINER" 5432/tcp | cut -d: -f2)
timeout 45 docker exec "$TENNIS_WEB_DB_CONTAINER" bash -c '
  until pg_isready -h 127.0.0.1 -U tennis_web_builder -d tennis_web_dev >/dev/null; do sleep 1; done
'
status=0
"${builder[@]}" > "$OUT/build.stdout" 2> "$OUT/build.stderr" || status=$?
printf '%s\n' "$status" > "$OUT/build.exit"
if (( status )); then
  printf 'Build exited %s. See build.stderr in the private evidence directory.\n' "$status" >&2
  exit "$status"
fi
export DATABASE_URL="postgresql+psycopg://tennis_web_builder:tennis_web_builder@127.0.0.1:$TENNIS_WEB_DB_PORT/tennis_web_dev"
if [[ $policy == --no-fact-policy ]]; then
  read -r owner context < <(jq -r '[.owner_team_id, .match_context_id] | @tsv' "$OUT/prepared-scope.json")
  manifest=$(jq -er .release_manifest_sha256 "$OUT/outcome-gt.json")
  gt=$(jq -er .gt_sha256 "$OUT/outcome-gt.json")
  /usr/bin/time -f '%e' -o "$OUT/statistics.seconds" \
    .venv/bin/python -m src.tennis_scene.analytics metrics generate \
      --mode reviewed_sequence --owner-team "$owner" --match-context "$context" \
      --manifest-sha256 "$manifest" --identity-manifest-sha256 "$manifest" \
      --terminal-gt-sha256 "$gt" --terminal-gt-sources human_reviewed,human_corrected \
      --terminal-gt-min-confidence high > "$OUT/statistics.json" 2>> "$OUT/build.stderr"
fi
export TENNIS_WEB_ADMIN_DATABASE_URL="$DATABASE_URL" TENNIS_WEB_C16_DIR="$OUT/players"
read -r player_sha _ < <(sha256sum "$player_file")
mkdir "$TENNIS_WEB_C16_DIR" "$OUT/tables"
cp -- "$player_file" "$TENNIS_WEB_C16_DIR/$player_sha.json"
admin=(.venv/bin/python -m src.tennis_web.backend.admin)
"${admin[@]}" db upgrade > "$OUT/web-schema.json" 2>> "$OUT/build.stderr"
"${admin[@]}" publish-match-list > "$OUT/publish-match-list.json" 2>> "$OUT/build.stderr"

psql=(docker exec -i "$TENNIS_WEB_DB_CONTAINER" psql -X -v ON_ERROR_STOP=1 -U tennis_web_builder -d tennis_web_dev)
tables=(
  match_contexts published_match_summaries clips points ball_events serve_attempts
  shot_hitter_estimates shot_geometry_features player_identity_maps team_pair_assignments
  player_position_samples point_outcome_gt_labels point_score_predictions metric_snapshots
)
printf 'table\trows\n' > "$OUT/table-counts.tsv"
for table in "${tables[@]}"; do
  "${psql[@]}" -c "\\copy (SELECT * FROM public.$table AS row ORDER BY row_to_json(row)::text COLLATE \"C\") TO STDOUT WITH CSV HEADER" \
    > "$OUT/tables/$table.csv"
  printf '%s\t%s\n' "$table" "$("${psql[@]}" -Atc "SELECT count(*) FROM public.$table")" >> "$OUT/table-counts.tsv"
done

.venv/bin/python "$script_dir/trace_web.py" "$OUT" > "$OUT/input-trace.json"
if [[ ${VERIFY_MATCH_API:-0} == 1 ]]; then
  .venv/bin/python "$script_dir/verify_web_api.py" "$OUT/statistics.json" "$match_directory" \
    > "$OUT/verify-api.json" 2>> "$OUT/build.stderr"
fi
(
  cd -- "$OUT"
  sha256sum implementation-head input-trace.json statistics.json table-counts.tsv tables/*.csv > SHA256SUMS
  sha256sum --check --status SHA256SUMS
)
jq '{clip_count, statistics_version, cells:(.metric_snapshots|length)}' "$OUT/statistics.json"
cat "$OUT/table-counts.tsv"

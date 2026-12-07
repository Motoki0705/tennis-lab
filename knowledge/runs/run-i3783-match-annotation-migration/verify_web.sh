#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
baseline=$(realpath -e -- "${ANNOTATION_WEB_BASELINE:?Set the directory of the frozen PR 3796 Web exports}")
evidence="${ANNOTATION_WEB_OUTPUT:-outputs/tennis_scene/annotation_migration/issue-3783}"
(
  cd "$baseline"
  sha256sum --quiet --check "$SCRIPT_DIR/../run-match-input-migration/web-baseline-sha256.txt"
)
read -r c16_sha _ < <(sha256sum "$baseline/match-default.json")

mkdir -p "$evidence"
export OUT
OUT=$(mktemp -d "$(realpath -e -- "$evidence")/web.XXXXXXXX")
printf '%s\n' "${OUT##*/}"
export DATA_ROOT="$PWD/data"
export C16_PLAYER="$baseline/match-default.json"
export TENNIS_WEB_DB_OWNER="annotation-3783-${OUT##*.}-$$"
export TENNIS_WEB_DB_CONTAINER="tennis-web-$TENNIS_WEB_DB_OWNER"
export TENNIS_WEB_DB_VOLUME="$TENNIS_WEB_DB_CONTAINER-pgdata"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
label="org.tennis-lab.tennis-web.v6-owner=$TENNIS_WEB_DB_OWNER"

docker volume create --label "$label" "$TENNIS_WEB_DB_VOLUME" >/dev/null
trap 'docker stop "$TENNIS_WEB_DB_CONTAINER" >/dev/null 2>&1 || true; docker volume rm "$TENNIS_WEB_DB_VOLUME" >/dev/null 2>&1 || true' EXIT
docker run --detach --rm --name "$TENNIS_WEB_DB_CONTAINER" --network bridge \
  --label "$label" --publish "127.0.0.1::5432" \
  --mount "type=volume,source=$TENNIS_WEB_DB_VOLUME,target=/var/lib/postgresql/data" \
  --env POSTGRES_DB=tennis_web_dev --env POSTGRES_USER=tennis_web_builder \
  --env POSTGRES_PASSWORD=tennis_web_builder postgres:17 >/dev/null
export TENNIS_WEB_DB_PORT
TENNIS_WEB_DB_PORT=$(docker port "$TENNIS_WEB_DB_CONTAINER" 5432/tcp | cut -d: -f2)
timeout 45 docker exec "$TENNIS_WEB_DB_CONTAINER" bash -c '
  until pg_isready -h 127.0.0.1 -U tennis_web_builder -d tennis_web_dev >/dev/null; do sleep 1; done
'

if ! bash src/tennis_web/deployment/build-v6.sh > "$OUT/build.stdout" 2> "$OUT/build.stderr"; then
  printf '%s\n' 'Web build failed. See build.stderr in the local evidence directory.'
  exit 1
fi
cat "$OUT/build.stdout"
export DATABASE_URL="postgresql+psycopg://tennis_web_builder:tennis_web_builder@127.0.0.1:$TENNIS_WEB_DB_PORT/tennis_web_dev"
c16_registry="$OUT/c16"
mkdir "$c16_registry" "$OUT/tables"
ln -s "$C16_PLAYER" "$c16_registry/$c16_sha.json"
TENNIS_WEB_ADMIN_DATABASE_URL="$DATABASE_URL" \
  .venv/bin/python -m src.tennis_web.backend.admin db upgrade > "$OUT/web-schema.json"
TENNIS_WEB_ADMIN_DATABASE_URL="$DATABASE_URL" TENNIS_WEB_C16_DIR="$c16_registry" \
  .venv/bin/python -m src.tennis_web.backend.admin publish-match-list > "$OUT/publish-match-list.json"
psql=(docker exec -i "$TENNIS_WEB_DB_CONTAINER" psql -X -v ON_ERROR_STOP=1 -U tennis_web_builder -d tennis_web_dev)
tables=(
  match_contexts published_match_summaries clips points ball_events serve_attempts
  shot_hitter_estimates shot_geometry_features player_identity_maps team_pair_assignments
  player_position_samples point_outcome_gt_labels point_score_predictions metric_snapshots
)
for table in "${tables[@]}"; do
  "${psql[@]}" -c "\\copy (SELECT * FROM public.$table AS r ORDER BY row_to_json(r)::text COLLATE \"C\") TO STDOUT WITH CSV HEADER" \
    > "$OUT/tables/$table.csv"
done
comparison=0
.venv/bin/python -B "$SCRIPT_DIR/positioning_inputs.py" "$OUT" > "$OUT/positioning-inputs.json" || comparison=$?
if [[ $comparison == 0 ]]; then
  jq '{only_changed_field, position_inputs:(.inputs | length), historical}' "$OUT/positioning-inputs.json"
  .venv/bin/python -B "$SCRIPT_DIR/compare_web.py" "$baseline" "$OUT" | tee "$OUT/comparison.json" || comparison=$?
fi
# The Web API fixtures configure their own C16 registry and admin database scope.
env -u TENNIS_WEB_C16_DIR -u TENNIS_WEB_ADMIN_DATABASE_URL CI_REQUIRE_POSTGRES=1 \
  .venv/bin/python -m pytest -q -n 0 --durations=10 \
  tests/integration/tennis_scene/analytics/test_outcome_gt_postgres.py \
  src/tennis_web/tests/test_sequence_api.py > "$OUT/pytest.log" 2>&1 || {
    tail -20 "$OUT/pytest.log"
    exit 1
  }
tail -8 "$OUT/pytest.log"
exit "$comparison"

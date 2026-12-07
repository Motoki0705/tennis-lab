#!/usr/bin/env bash
# Prepare reviewed_sequence, Auto and independent GT inputs in a fresh local PostgreSQL container.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${DATA_ROOT:?Path to the data root}" "${C16_PLAYER:?Path to the pinned match-default.json}" \
  "${OUT:?Directory for receipts}" "${TENNIS_WEB_DB_CONTAINER:?New dedicated container name}" \
  "${TENNIS_WEB_DB_OWNER:?Owner label for the dedicated container and data volume}"

export DATA_ROOT C16_PLAYER TENNIS_WEB_DB_CONTAINER TENNIS_WEB_DB_OWNER
DATA_ROOT=$(realpath "$DATA_ROOT")
C16_PLAYER=$(realpath "$C16_PLAYER")
receipts=$(realpath -m "$OUT")
export TENNIS_WEB_DB_VOLUME="$TENNIS_WEB_DB_CONTAINER"
if docker container inspect "$TENNIS_WEB_DB_CONTAINER" >/dev/null 2>&1 ||
    docker volume inspect "$TENNIS_WEB_DB_VOLUME" >/dev/null 2>&1; then
    echo 'Provide a new container and volume name.' >&2
    exit 1
fi

export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
read -r manifest links annotation < <(.venv/bin/python - <<'PY'
from src.tennis_scene.analytics.ingest.published_clip import MATCH_ANNOTATION_SHA256
from src.tennis_scene.analytics.point_outcome.sequence.meiji import V6_IDENTITY_LINKS, V6_MANIFEST

print(V6_MANIFEST, V6_IDENTITY_LINKS, MATCH_ANNOTATION_SHA256)
PY
)
meiji="$DATA_ROOT/tennis_multiview/processed/meiji_4cam"
release="$meiji/benchmarks/multiview-v6"
match_directory="$DATA_ROOT/tennis_multiview/matches/match_001"
settings="knowledge/runs/run-i2935-v5-analytics-modes/match-settings.json"
settings_pin=278a0d9b7af3de4c5ea09272decfa12239a34cd4d4419390e2e3e951a1e56f79
printf '%s  %s\n' "$settings_pin" "$settings" | sha256sum --check --status

mkdir -p "$receipts"
owner_label="org.tennis-lab.tennis-web.v6-owner"
instance_label="org.tennis-lab.tennis-web.v6-instance"
instance=$(.venv/bin/python -c 'from secrets import token_hex; print(token_hex(16))')
labels=(--label "$owner_label=$TENNIS_WEB_DB_OWNER" --label "$instance_label=$instance")
docker volume create "${labels[@]}" "$TENNIS_WEB_DB_VOLUME" >/dev/null
container_id=$(docker create --name "$TENNIS_WEB_DB_CONTAINER" "${labels[@]}" \
    --publish 127.0.0.1::5432 \
    --mount "type=volume,source=$TENNIS_WEB_DB_VOLUME,target=/var/lib/postgresql/data" \
    --env POSTGRES_USER=tennis_web_builder --env POSTGRES_PASSWORD=tennis_web_builder \
    --env POSTGRES_DB=tennis_web_dev postgres:17 -c "cluster_name=$instance")
# The stopped container now holds a reference to this volume. Validate before
# running the PostgreSQL entrypoint, which can initialize or alter the volume.
if ! docker volume inspect "$TENNIS_WEB_DB_VOLUME" | jq -e \
    --arg owner_label "$owner_label" --arg owner "$TENNIS_WEB_DB_OWNER" \
    --arg instance_label "$instance_label" --arg instance "$instance" \
    '.[0].Labels | .[$owner_label] == $owner and .[$instance_label] == $instance' >/dev/null; then
    printf '%s\n' 'The mounted volume was not created by this preparation.' >&2
    exit 1
fi
docker start "$container_id" >/dev/null
address=$(docker port "$container_id" 5432/tcp)
[[ $address =~ ^127\.0\.0\.1:[0-9]+$ ]]
export TENNIS_WEB_DB_PORT="${address##*:}"
export TENNIS_WEB_DB_CONTAINER_ID="$container_id" TENNIS_ANALYTICS_EXPECTED_CLUSTER="$instance"
jq -n --arg container "$TENNIS_WEB_DB_CONTAINER" --arg id "$container_id" --argjson port "$TENNIS_WEB_DB_PORT" \
    '{container:$container, container_id:$id, port:$port, reviewed_database:"tennis_web_dev", auto_database:"tennis_analytics"}' \
    > "$receipts/database.json"
timeout 60 bash -c 'until docker exec "$1" pg_isready -q -h 127.0.0.1 -U tennis_web_builder -d tennis_web_dev; do sleep 1; done' _ "$container_id"

OUT="$receipts/reviewed" bash src/tennis_web/deployment/build-v6.sh --prepare
psql=(docker exec -i "$container_id" psql -X -v ON_ERROR_STOP=1 -U tennis_web_builder)
"${psql[@]}" -d tennis_web_dev -q -c 'CREATE DATABASE tennis_analytics'
export DATABASE_URL="postgresql+psycopg://tennis_web_builder:tennis_web_builder@127.0.0.1:$TENNIS_WEB_DB_PORT/tennis_analytics"
run() {
    local name=$1
    shift
    printf '%s\n' "$name"
    /usr/bin/time -f '%e' -o "$receipts/$name.seconds" \
        .venv/bin/python -m src.tennis_scene.analytics "$@" > "$receipts/$name.json"
}
run auto-gt-upgrade db upgrade
run auto-gt-schema db check
owner=$("${psql[@]}" -d tennis_analytics -Atq <<'SQL'
INSERT INTO organizations (slug, name) VALUES ('meiji-v6', 'Meiji V6');
INSERT INTO teams (organization_id, slug, name)
    SELECT id, 'meiji-v6', 'Meiji V6' FROM organizations WHERE slug = 'meiji-v6'
    RETURNING id;
SQL
)
common=(--manifest-sha256 "$manifest" --owner-team "$owner")
run auto-ingest ingest --mode auto --clip-boundaries oracle --match-settings "$settings" \
    --release-root "$release" "${common[@]}" \
    --auto-identity-dir "$meiji/benchmarks/multiview-v6-identity/$manifest/match_default" --identity-links-sha256 "$links"
run gt-ingest ingest --mode gt --release-root "$release" "${common[@]}" \
    --data-root "$DATA_ROOT" --match-directory "$match_directory" --annotation-sha256 "$annotation"
gt_scope=(--benchmark "$release" "${common[@]}" --ingest-run "$(jq -er .ingest_run_id "$receipts/gt-ingest.json")")
for stage in hitter geometry identity; do
    run "gt-$stage" "$stage" "${gt_scope[@]}"
done
run gt-outcome-gt outcome-gt store "${gt_scope[@]}" --match-directory "$match_directory" \
    --terminal-gt-sha256 "$(jq -er .gt_sha256 "$receipts/reviewed/outcome-gt.json")"

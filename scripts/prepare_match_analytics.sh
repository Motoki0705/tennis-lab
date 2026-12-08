#!/usr/bin/env bash
# Prepare sequence, Auto and independent GT inputs in a fresh local PostgreSQL container.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ $# -lt 3 || $# -gt 4 || ($# -eq 4 && $4 != --complete) ]]; then
    printf '%s\n' 'Usage: prepare_match_analytics.sh MATCH_DIRECTORY AUTO_SETTINGS AUTO_SETTINGS_SHA256 [--complete]' >&2
    exit 2
fi
complete=${4:-}
: "${OUT:?Directory for receipts}" "${TENNIS_WEB_DB_CONTAINER:?New dedicated container name}" \
  "${TENNIS_WEB_DB_OWNER:?Owner label for the dedicated container and data volume}"

match_directory=$(realpath --no-symlinks --relative-to="$PWD" "$1")
settings=$(realpath --no-symlinks --relative-to="$PWD" "$2")
settings_pin=$3
receipts=$(realpath --no-symlinks --relative-to="$PWD" -m "$OUT")
if [[ ! $settings_pin =~ ^[0-9a-f]{64}$ ]]; then
    printf '%s\n' 'AUTO_SETTINGS_SHA256 must be a lowercase SHA-256.' >&2
    exit 2
fi
if ! printf '%s  %s\n' "$settings_pin" "$settings" | sha256sum --check --status; then
    printf '%s\n' 'Automatic scoring settings SHA-256 mismatch.' >&2
    exit 1
fi
if [[ $complete == --complete ]]; then
    mkdir -p -- "$(dirname -- "$receipts")"
    if ! mkdir -- "$receipts"; then
        printf '%s\n' 'Provide a new output directory for --complete.' >&2
        exit 1
    fi
fi
mkdir -p -- "$receipts"
pinned_settings="$receipts/auto-settings-$settings_pin.json"
if [[ ! -f $pinned_settings ]]; then
    (set -o noclobber; cat -- "$settings" > "$pinned_settings")
fi
if ! printf '%s  %s\n' "$settings_pin" "$pinned_settings" | sha256sum --check --status; then
    printf '%s\n' 'Automatic scoring settings SHA-256 mismatch.' >&2
    exit 1
fi

export TENNIS_WEB_DB_CONTAINER TENNIS_WEB_DB_OWNER
export TENNIS_WEB_DB_VOLUME="$TENNIS_WEB_DB_CONTAINER"
if docker container inspect "$TENNIS_WEB_DB_CONTAINER" >/dev/null 2>&1 ||
    docker volume inspect "$TENNIS_WEB_DB_VOLUME" >/dev/null 2>&1; then
    echo 'Provide a new container and volume name.' >&2
    exit 1
fi

export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
read -r match_id manifest links annotation < <(.venv/bin/python - "$match_directory" <<'PY'
import sys
from pathlib import Path

from src.tennis_scene.human_annotation.storage import load_annotation
from src.tennis_scene.match_manifest import read_match_inventory
from src.tennis_scene.player_identity.sidecars import read_match_identity_sidecars

inventory = read_match_inventory(Path(sys.argv[1]))
_, annotation = load_annotation(inventory.layout)
links = read_match_identity_sidecars(inventory)
print(inventory.layout.match_id, inventory.manifest_sha256, links.links_sha256, annotation)
PY
)

mkdir -p "$receipts"
git rev-parse HEAD > "$receipts/implementation-head"
owner_label="org.tennis-lab.tennis-web.owner"
instance_label="org.tennis-lab.tennis-web.instance"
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

printf 'OUT=%q ' "$receipts/reviewed" > "$receipts/commands.sh"
printf '%q ' bash src/tennis_web/deployment/build-match.sh "$match_directory" --prepare >> "$receipts/commands.sh"
printf '\n' >> "$receipts/commands.sh"
OUT="$receipts/reviewed" /usr/bin/time -f '%e' -o "$receipts/reviewed-prepare.seconds" \
    bash src/tennis_web/deployment/build-match.sh "$match_directory" --prepare
psql=(docker exec -i "$container_id" psql -X -v ON_ERROR_STOP=1 -U tennis_web_builder)
"${psql[@]}" -d tennis_web_dev -q -c 'CREATE DATABASE tennis_analytics'
export DATABASE_URL="postgresql+psycopg://tennis_web_builder:tennis_web_builder@127.0.0.1:$TENNIS_WEB_DB_PORT/tennis_analytics"
timed_python() {
    local name=$1
    shift
    printf '%q ' .venv/bin/python "$@" >> "$receipts/commands.sh"
    printf '\n' >> "$receipts/commands.sh"
    printf '%s\n' "$name"
    /usr/bin/time -f '%e' -o "$receipts/$name.seconds" \
        .venv/bin/python "$@" > "$receipts/$name.json"
}
run() {
    local name=$1
    shift
    timed_python "$name" -m src.tennis_scene.analytics "$@"
}
run auto-gt-upgrade db upgrade
run auto-gt-schema db check
auto_owner=$("${psql[@]}" -d tennis_analytics -Atq -v match_id="$match_id" <<'SQL'
INSERT INTO organizations (slug, name) VALUES ('tennis-analytics', 'Tennis Analytics');
INSERT INTO teams (organization_id, slug, name)
    SELECT id, :'match_id', :'match_id' FROM organizations WHERE slug = 'tennis-analytics'
    RETURNING id;
SQL
)
common=(--match-directory "$match_directory" --manifest-sha256 "$manifest" --owner-team "$auto_owner")
run auto-ingest ingest --mode auto --clip-boundaries oracle --match-settings "$pinned_settings" \
    --match-settings-sha256 "$settings_pin" "${common[@]}"
run gt-ingest ingest --mode gt "${common[@]}" --annotation-sha256 "$annotation"
gt_scope=("${common[@]}" --ingest-run "$(jq -er .ingest_run_id "$receipts/gt-ingest.json")")
for stage in hitter geometry identity; do
    run "gt-$stage" "$stage" "${gt_scope[@]}"
done
run gt-outcome-gt outcome-gt store "${gt_scope[@]}" --annotation-sha256 "$annotation"
terminal_gt=$(jq -er .gt_sha256 "$receipts/gt-outcome-gt.json")
test "$terminal_gt" = "$(jq -er .gt_sha256 "$receipts/reviewed/outcome-gt.json")" || {
    printf '%s\n' 'The GT and sequence databases selected different outcome references.' >&2
    exit 1
}

if [[ $complete != --complete ]]; then
    exit 0
fi

auto_database=$DATABASE_URL
reviewed_database="${DATABASE_URL%/*}/tennis_web_dev"
gt_match=$(jq -er .match_context_id "$receipts/gt-ingest.json")
visual="$match_directory/evaluation/visual_hitters.json"
if ! printf '%s  %s\n' "$settings_pin" "$pinned_settings" | sha256sum --check --status; then
    printf '%s\n' 'Automatic scoring settings SHA-256 mismatch.' >&2
    exit 1
fi
sha256sum "$match_directory/manifest.json" "$match_directory/SHA256SUMS" "$visual" \
    > "$receipts/inputs.sha256"
printf '%s  %s\n' "$settings_pin" "$pinned_settings" >> "$receipts/inputs.sha256"
read -r visual_sha _ < <(sha256sum "$visual")
jq -n --arg manifest "$manifest" --arg links "$links" --arg annotation "$annotation" \
    --arg terminal_gt "$terminal_gt" --arg visual "$visual_sha" --arg settings "$settings_pin" \
    '{manifest:$manifest, identity_links:$links, match_annotations:$annotation, outcome_gt:$terminal_gt,
      visual_hitter:$visual, auto_settings:$settings}' > "$receipts/input-pins.json"
for mode in reviewed_sequence annotated_sequence auto; do
    stem="$receipts/$mode"
    mkdir -p "$stem"
    statistics_gt=()
    if [[ $mode == auto ]]; then
        export DATABASE_URL="$auto_database"
        unset FACTS_REFERENCE_DATABASE_URL
        match=$(jq -er .match_context_id "$receipts/auto-ingest.json")
        owner=$auto_owner
        fact_mode=()
        qa_gt=()
    else
        export DATABASE_URL="$reviewed_database" FACTS_REFERENCE_DATABASE_URL="$auto_database"
        match=$(jq -er .match_context_id "$receipts/reviewed/prepared-scope.json")
        owner=$(jq -er .owner_team_id "$receipts/reviewed/prepared-scope.json")
        fact_mode=(--statistics-mode "$mode")
        qa_gt=(--gt-release-sha256 "$terminal_gt")
        if [[ $mode == reviewed_sequence ]]; then
            statistics_gt=(--terminal-gt-sha256 "$terminal_gt" --terminal-gt-sources human_reviewed,human_corrected
                --terminal-gt-min-confidence high)
        fi
    fi
    scope=(--owner-team "$owner" --match-context "$match")
    printf '# %s\n' "$mode" >> "$receipts/commands.sh"
    audits=("${scope[@]}" "${fact_mode[@]}" --reference-match-context "$gt_match"
        --match-directory "$match_directory" --manifest-sha256 "$manifest" --terminal-gt-sha256 "$terminal_gt")
    run "$mode/facts" facts export "${scope[@]}" "${fact_mode[@]}" --terminal-gt-sha256 "$terminal_gt"
    run "$mode/audit" facts audit "${audits[@]}"
    run "$mode/derive-policy" facts policy derive --audit "$stem/audit.json" --output "$stem/policy.json"
    for reading in strict teacher practical; do
        run "$mode/$reading" facts read "${scope[@]}" "${fact_mode[@]}" --terminal-gt-sha256 "$terminal_gt" \
            --mode "$reading" --policy "$stem/policy.json"
    done
    run "$mode/audit-with-policy" facts audit "${audits[@]}" --policy "$stem/policy.json" \
        --comparison-output "$stem/policy-comparison.json" --scenes-output "$stem/scenes.json"
    run "$mode/statistics" metrics generate --mode "$mode" "${scope[@]}" \
        --manifest-sha256 "$manifest" --identity-manifest-sha256 "$manifest" "${statistics_gt[@]}" \
        --fact-policy "$stem/policy.json"
    timed_python "$mode/qa-snapshot" -m src.tasks.event_vlm.db_qa snapshot "${scope[@]}" --output "$stem/snapshot.json"
    timed_python "$mode/qa-generation" -m src.tasks.event_vlm.db_qa generate --snapshot "$stem/snapshot.json" \
        --snapshot-sha256 "$(jq -er .snapshot_sha256 "$stem/qa-snapshot.json")" --policy "$stem/policy.json" \
        "${qa_gt[@]}" --output "$stem/qa"
done
(
    cd "$receipts"
    manifest_temp=$(mktemp .outputs.sha256.XXXXXXXX)
    trap 'rm -- "$manifest_temp"' EXIT
    find . -type f ! -name outputs.sha256 ! -path "./$manifest_temp" -print0 \
        | sort -z | xargs -0 sha256sum > "$manifest_temp"
    mv -- "$manifest_temp" outputs.sha256
    trap - EXIT
)

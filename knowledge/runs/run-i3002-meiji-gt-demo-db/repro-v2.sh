#!/usr/bin/env bash
# From the implementation checkout, load the delivered v1 into a fresh PostgreSQL 17 database.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/pins.sh"
out=${OUT:?}
version_dir=${VERSION_DIR:?}
source_db=${PGDATABASE:?}
restore_db=${RESTORE_DB:?}
pg_container=${PG_CONTAINER:?}
pg_user=${PGUSER:?}
v1_dump=${V1_DUMP:?path to the delivered v1 SQL dump}
: "${DATABASE_URL:?PostgreSQL URL for the source database}"
psql() { docker exec -i "$pg_container" psql -X -v ON_ERROR_STOP=1 -U "$pg_user" "$@"; }

[[ $source_db != "$restore_db" ]]
[[ $(psql -d "$source_db" -Atc 'SHOW server_version_num') == 17???? ]]
[[ $(psql -d "$source_db" -Atc "SELECT to_regclass('public.alembic_version') IS NULL") == t ]]
printf '%s  %s\n' a3369fc774e3aeb62fb21d3cb852b4712d515deb855e8f0228f67ec95bedf97d "$v1_dump" | sha256sum --check --status
mkdir -p "$out" "$version_dir"
psql -d "$source_db" --single-transaction < "$v1_dump" > "$out/restore-v1.log"
psql -d "$source_db" -Atc "
    SELECT json_build_object('ingest_run_id', ingest_run_id, 'match_context_id', id, 'owner_team_id', owner_team_id)
    FROM match_contexts WHERE dataset_id = 'meiji_4cam' AND video_id = 'video_000'
" > "$out/ingest.json"
export OWNER
OWNER=$(jq -er .owner_team_id "$out/ingest.json")
match=$(jq -er .match_context_id "$out/ingest.json")

bash "$SCRIPT_DIR/generate.sh"
/usr/bin/time -f '%e' -o "$out/v2.seconds" .venv/bin/python -m src.tennis_scene.analytics metrics generate \
    --mode gt --owner-team "$OWNER" --match-context "$match" \
    --manifest-sha256 "$manifest" --identity-manifest-sha256 "$manifest" \
    --terminal-gt-sha256 "$terminal_gt" --terminal-gt-sources ai_draft,human_reviewed,human_corrected \
    --terminal-gt-min-confidence low --terminal-gt-reference-below-high --geometry-line-call-reference \
    > "$out/v2.json"
.venv/bin/python -B "$SCRIPT_DIR/summarize-v2.py" "$out/high.json" "$out/max.json" "$out/v2.json" > "$out/metrics-v2.json"
jq -e .geometry_line_call_comparison "$out/v2.json" > "$version_dir/geometry-line-call-comparison.json"
bash "$SCRIPT_DIR/dump_and_verify.sh"

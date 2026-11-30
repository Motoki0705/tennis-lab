#!/usr/bin/env bash
# From the v3 implementation checkout, regenerate three scopes from the delivered v2.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/pins.sh"
out=${OUT:?}
version_dir=${VERSION_DIR:?}
source_db=${PGDATABASE:?}
restore_db=${RESTORE_DB:?}
pg_container=${PG_CONTAINER:?}
pg_user=${PGUSER:?}
v2_dump=${V2_DUMP:?path to the delivered v2 SQL dump}
: "${DATABASE_URL:?PostgreSQL URL for the source database}"
psql() { docker exec -i "$pg_container" psql -X -v ON_ERROR_STOP=1 -U "$pg_user" "$@"; }

[[ $source_db != "$restore_db" ]]
[[ $(psql -d "$source_db" -Atc 'SHOW server_version_num') == 17???? ]]
[[ $(psql -d "$source_db" -Atc "SELECT to_regclass('public.alembic_version') IS NULL") == t ]]
printf '%s  %s\n' ed2f05e939b0e44a25f9984f3c9f250185a2086f111b3e98f9f7512bbbe57047 "$v2_dump" | sha256sum --check --status
mkdir -p "$out" "$version_dir"
psql -d "$source_db" --single-transaction < "$v2_dump" > "$out/restore-v2.log"
psql -d "$source_db" -Atc "
    SELECT json_build_object('ingest_run_id', ingest_run_id, 'match_context_id', id, 'owner_team_id', owner_team_id)
    FROM match_contexts WHERE dataset_id = 'meiji_4cam' AND video_id = 'video_000'
" > "$out/ingest.json"
export OWNER
OWNER=$(jq -er .owner_team_id "$out/ingest.json")
match=$(jq -er .match_context_id "$out/ingest.json")
psql -d "$source_db" -Atc "
    SELECT json_agg(to_jsonb(s) - ARRAY['created_at', 'updated_at'] ORDER BY id)
    FROM metric_snapshots AS s
" > "$out/v2-prior-snapshots.json"
# This database was empty before the pinned restore. Rebuild its derived snapshots.
psql -d "$source_db" -c 'TRUNCATE public.metric_snapshots RESTART IDENTITY'

bash "$SCRIPT_DIR/generate.sh"
/usr/bin/time -f '%e' -o "$out/v3.seconds" .venv/bin/python -m src.tennis_scene.analytics metrics generate \
    --mode gt --owner-team "$OWNER" --match-context "$match" \
    --manifest-sha256 "$manifest" --identity-manifest-sha256 "$manifest" \
    --terminal-gt-sha256 "$terminal_gt" --terminal-gt-sources ai_draft,human_reviewed,human_corrected \
    --terminal-gt-min-confidence low --terminal-gt-reference-below-high --geometry-line-call-reference \
    > "$out/v3.json"
.venv/bin/python -B "$SCRIPT_DIR/summarize-v3.py" "$out" > "$out/metrics-v3.json"
jq -e .geometry_line_call_comparison "$out/v3.json" > "$version_dir/geometry-line-call-comparison.json"
bash "$SCRIPT_DIR/dump_and_verify.sh"

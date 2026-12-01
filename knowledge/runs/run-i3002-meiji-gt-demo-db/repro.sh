#!/usr/bin/env bash
# Run from the pinned implementation checkout with an empty source database.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${OUT:?working output directory}
pg_container=${PG_CONTAINER:?dedicated PostgreSQL 17 container}
source_db=${PGDATABASE:?empty source database}
restore_db=${RESTORE_DB:?new restore database name}
pg_user=${PGUSER:?}
: "${DATABASE_URL:?PostgreSQL URL for the source database}"
: "${DATA_ROOT:?}" "${VERSION_DIR:?dump output directory}"
psql() { docker exec -i "$pg_container" psql -X -v ON_ERROR_STOP=1 -U "$pg_user" "$@"; }

[[ $source_db != "$restore_db" ]]
[[ $(psql -d "$source_db" -Atc 'SHOW server_version_num') == 17???? ]]
[[ $(psql -d "$source_db" -Atc "SELECT to_regclass('public.alembic_version') IS NULL") == t ]]
.venv/bin/python -m src.tennis_scene.analytics db upgrade
OWNER=$(psql -d "$source_db" --single-transaction -qAt <<'SQL'
WITH org AS (
    INSERT INTO organizations (slug, name) VALUES ('meiji-demo', 'Meiji demo') RETURNING id
)
INSERT INTO teams (organization_id, slug, name)
SELECT id, 'meiji-demo', 'Meiji demo' FROM org RETURNING id;
SQL
)
export OWNER

bash "$SCRIPT_DIR/prepare.sh"
bash "$SCRIPT_DIR/generate.sh"
bash "$SCRIPT_DIR/dump_and_verify.sh"
psql -d "$restore_db" > "$out/audit.txt" <<'SQL'
WITH labels AS (
    SELECT s.id, s.owner_team_id, s.estimate_kind, ref.label_id, ref.confidence, ref.source_kind,
           (s.source_ids->'denominator_support_outcome_gt_label_ids') @> jsonb_build_array(ref.label_id) AS in_denominator
    FROM metric_snapshots AS s
    CROSS JOIN LATERAL jsonb_to_recordset(s.filters#>'{confirmation_evidence,outcome_gt_labels}')
        AS ref(label_id bigint, confidence text, source_kind text)
)
SELECT count(*) AS label_refs,
       count(DISTINCT labels.id) AS cells_with_label_refs,
       count(*) FILTER (WHERE g.id IS NULL OR (labels.confidence, labels.source_kind)
                                               IS DISTINCT FROM (g.confidence, g.label_source_kind)) AS mismatches,
       count(*) FILTER (WHERE labels.estimate_kind = 'exact' AND labels.in_denominator
                              AND labels.confidence IN ('medium', 'low')) AS exact_lower_confidence_refs_in_denominator
FROM labels
LEFT JOIN point_outcome_gt_labels AS g ON g.id = labels.label_id AND g.owner_team_id = labels.owner_team_id;

WITH geometry AS (
    SELECT s.id, s.owner_team_id, e.geom_event_id::bigint AS geom_event_id
    FROM metric_snapshots AS s
    CROSS JOIN LATERAL jsonb_array_elements_text(s.source_ids->'denominator_ball_event_ids') AS e(geom_event_id)
    WHERE s.metric_id = 'conditional.landing_geometry_out_rate' AND s.estimate_kind = 'reference'
)
SELECT count(DISTINCT geometry.id) AS geometry_cells,
       count(*) AS geometry_refs,
       count(*) FILTER (WHERE g.id IS NULL OR g.landing_source_kind IS DISTINCT FROM 'observed'
                              OR g.landing_result IS NULL
                              OR g.landing_result NOT IN ('in', 'out_long', 'out_wide', 'out_both')) AS invalid_refs
FROM geometry
LEFT JOIN shot_geometry_features AS g ON g.ball_event_id = geometry.geom_event_id AND g.owner_team_id = geometry.owner_team_id;

SELECT count(*) AS snapshots,
       count(*) FILTER (WHERE NOT filters ? 'confirmation_evidence' OR NOT filters ? 'input_policy' OR source_ids IS NULL) AS missing_provenance,
       count(*) FILTER (WHERE filters->>'mode' <> 'gt' OR filters#>>'{input_policy,oracle_clip_boundaries}' <> 'true') AS unexpected_input
FROM metric_snapshots;

SELECT count(*) AS clips,
       count(*) FILTER (WHERE jsonb_array_length(metadata_json->'source_media') = 4
                              AND jsonb_array_length(metadata_json->'camera_origins') = 4) AS four_camera_clips
FROM clips;
SQL
.venv/bin/python "$SCRIPT_DIR/summarize.py" "$out/high.json" "$out/max.json" > "$out/metrics.json"

#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
: "${DATA_ROOT:?Set DATA_ROOT to the directory containing tennis_multiview}" \
  "${C16_PLAYER:?Set C16_PLAYER to the pinned match-default.json}" \
  "${OUT:?Set OUT to a directory for the build receipts}"
test -r "$DATA_ROOT/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/manifest.json"
test -r "$C16_PLAYER"

compose=(docker compose --project-name tennis-web-dev --file src/tennis_web/deployment/compose.yaml)
"${compose[@]}" up -d --wait
export DATABASE_URL="postgresql+psycopg://tennis_web_builder:tennis_web_builder@127.0.0.1:${TENNIS_WEB_DB_PORT:-55438}/tennis_web_dev"
psql=("${compose[@]}" exec -T postgres psql -X -v ON_ERROR_STOP=1 -U tennis_web_builder -d tennis_web_dev)
"${psql[@]}" -q -f - <src/tennis_web/deployment/init-reader.sql
.venv/bin/python -m src.tennis_scene.analytics db upgrade 0009
OWNER=$("${psql[@]}" -Atq <<'SQL'
INSERT INTO organizations (slug, name) VALUES ('tennis-web-dev', 'Tennis Web Development')
    ON CONFLICT (slug) DO NOTHING;
INSERT INTO teams (organization_id, slug, name)
    SELECT id, 'meiji-v6', 'Meiji V6' FROM organizations WHERE slug = 'tennis-web-dev'
    ON CONFLICT (organization_id, slug) DO NOTHING;
SELECT teams.id FROM teams JOIN organizations ON teams.organization_id = organizations.id
    WHERE organizations.slug = 'tennis-web-dev' AND teams.slug = 'meiji-v6';
SQL
)
export OWNER

bash knowledge/runs/run-i3392-match-sequence-analytics/repro.sh build
jq '{clip_count, mode, statistics_version, snapshot_count: (.metric_snapshots | length)}' "$OUT/statistics.json"

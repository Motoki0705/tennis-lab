#!/usr/bin/env bash
# V6 inputs and oracle/GT stages from run-i3276. Run from the repository root.
set -euo pipefail
: "${DATA_ROOT:?}" "${OUT:?}" "${DATABASE_URL:?}" "${PG_CONTAINER:?}"
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
source knowledge/runs/run-i2939-meiji-analytics-comparison/v5-pins.sh
manifest=24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
sums=f6cd65e6b93c5883110ea49272ccc8c928c165860aa155f2427c4e702b0a46a4
links=1c4ec231365bc6b39f23f4f884ec1c6c715449bfd3f04c2ef762647a23e35d10
terminal_gt=$(.venv/bin/python - <<'PIN'
from src.tennis_scene.analytics.outcome_gt.vocabulary import TERMINAL_GT_V2_SHA256

print(TERMINAL_GT_V2_SHA256)
PIN
)
release="$MEIJI_ROOT/benchmarks/multiview-v6"
identities="$MEIJI_ROOT/benchmarks/multiview-v6-identity/$manifest/match_default"
projects="$MEIJI_ROOT/projects.json"
gt="$MEIJI_ROOT/point_outcome_gt/terminal_cause_gt.v2.json"
serves="$MEIJI_ROOT/point_outcome_gt/observations_v1/serves.tsv"
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/build-head"
printf '%s  %s\n' "$manifest" "$release/manifest.json" "$sums" "$release/SHA256SUMS" \
  "$links" "$identities/player_identity_links.json" "$MATCH_SETTINGS_SHA256" "$MATCH_SETTINGS" \
  "$PROJECTS_SHA256" "$projects" "$terminal_gt" "$gt" "$SERVE_OBSERVATIONS_SHA256" "$serves" \
  > "$OUT/build-inputs.sha256"
sha256sum --strict --check "$OUT/build-inputs.sha256"
test "$(docker inspect --format '{{index .Config.Labels "org.tennis-lab.tennis-web.v6-owner"}}' "$PG_CONTAINER")" = parent-3714
test "$PG_CONTAINER" = tennis-lab-3714-audit-v6
psql=(docker exec -i "$PG_CONTAINER" psql -X -v ON_ERROR_STOP=1 -U tennis_analytics -d tennis_analytics)
loopback_cluster=$(.venv/bin/python - <<'PY'
from src.tennis_scene.analytics.db.connection import analytics_engine

engine = analytics_engine()
with engine.connect() as connection:
    print(connection.exec_driver_sql("SELECT system_identifier FROM pg_control_system()").scalar_one())
engine.dispose()
PY
)
test "$loopback_cluster" = "$("${psql[@]}" -Atqc 'SELECT system_identifier FROM pg_control_system()')"
run() {
  local name=$1
  shift
  printf '%s\n' "$name"
  /usr/bin/time -f '%e' -o "$OUT/$name.seconds" \
    .venv/bin/python -m src.tennis_scene.analytics "$@" > "$OUT/$name.json"
}
run upgrade db upgrade
run schema db check
owner=$("${psql[@]}" -Atq <<'SQL'
INSERT INTO organizations (slug, name) VALUES ('meiji-hold-audit', 'Meiji hold audit')
    ON CONFLICT (slug) DO NOTHING;
INSERT INTO teams (organization_id, slug, name)
    SELECT id, 'meiji-v6', 'Meiji V6' FROM organizations WHERE slug = 'meiji-hold-audit'
    ON CONFLICT (organization_id, slug) DO NOTHING;
SELECT teams.id FROM teams JOIN organizations ON organizations.id = teams.organization_id
    WHERE organizations.slug = 'meiji-hold-audit' AND teams.slug = 'meiji-v6';
SQL
)
common=(--manifest-sha256 "$manifest" --owner-team "$owner")
run auto-ingest ingest --mode auto --clip-boundaries oracle --match-settings "$MATCH_SETTINGS" \
  --release-root "$release" "${common[@]}" --auto-identity-dir "$identities" --identity-links-sha256 "$links"
run gt-ingest ingest --mode gt --release-root "$release" "${common[@]}" \
  --data-root "$DATA_ROOT" --projects "$projects" --projects-sha256 "$PROJECTS_SHA256"
gt_scope=(--benchmark "$release" "${common[@]}" --ingest-run "$(jq -er .ingest_run_id "$OUT/gt-ingest.json")")
for stage in hitter geometry identity; do
  run "gt-$stage" "$stage" "${gt_scope[@]}"
done
run gt-outcome-gt outcome-gt store "${gt_scope[@]}" --terminal-gt "$gt" --terminal-gt-sha256 "$terminal_gt" \
  --serve-observations "$serves" --serve-observations-sha256 "$SERVE_OBSERVATIONS_SHA256"

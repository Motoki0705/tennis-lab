#!/usr/bin/env bash
# Run against the same dedicated PostgreSQL 17 container used to build the demo.
set -euo pipefail

out=${OUT:?}
version_dir=${VERSION_DIR:?}
pg_container=${PG_CONTAINER:?}
source_db=${PGDATABASE:?}
restore_db=${RESTORE_DB:?}
pg_user=${PGUSER:?}
[[ $source_db != "$restore_db" ]]
mkdir -p "$version_dir"
dump="$version_dir/meiji_4cam_video_000_gt.sql"
[[ ! -e $dump ]]
psql() { docker exec -i "$pg_container" psql -X -v ON_ERROR_STOP=1 -U "$pg_user" "$@"; }
server_version=$(psql -d "$source_db" -Atc 'SHOW server_version_num')
[[ $server_version == 17???? ]]

docker exec "$pg_container" pg_dump -U "$pg_user" --format=plain --no-owner --no-privileges "$source_db" > "$dump.tmp"
docker exec "$pg_container" createdb -U "$pg_user" --template=template0 "$restore_db"
psql -d "$restore_db" --single-transaction < "$dump.tmp" > "$out/restore.log"
for side in source restored; do
  db=$source_db
  if [[ $side == restored ]]; then db=$restore_db; fi
  psql -q -d "$db" > "$out/$side-statistics.csv" <<'SQL'
SET TIME ZONE 'UTC';
COPY (SELECT * FROM public.metric_snapshots ORDER BY id) TO STDOUT WITH (FORMAT csv, HEADER true);
SQL
done
cmp "$out/source-statistics.csv" "$out/restored-statistics.csv"
mv "$dump.tmp" "$dump"
(cd "$version_dir" && sha256sum "${dump##*/}" > SHA256SUMS)
sha256sum "$out/source-statistics.csv" "$out/restored-statistics.csv"
wc -c "$dump" "$out/source-statistics.csv"

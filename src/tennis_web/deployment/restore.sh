#!/usr/bin/env bash
# Restore one backup into an empty Web database container and grant its roles.
set -euo pipefail

if [[ $# -ne 2 ]]; then
  printf '%s\n' 'Usage: restore.sh BACKUP_DIRECTORY CONTAINER' >&2
  exit 2
fi
backup=$(realpath -e "$1")
container=$2
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
connection=(-U tennis_web_builder -d tennis_web_dev)
psql=(docker exec -i "$container" psql -X -q -v ON_ERROR_STOP=1 "${connection[@]}")

cd "$backup"
sha256sum --quiet --strict -c SHA256SUMS
# Every file of the backup is listed, so nothing unchecked is restored.
diff <(sed 's/^[0-9a-f]*  //' SHA256SUMS | sort) <(find . -type f ! -name SHA256SUMS -printf '%P\n' | sort)

tables=$("${psql[@]}" -At -c \
  "SELECT count(*) FROM pg_tables WHERE schemaname NOT IN ('pg_catalog', 'information_schema')")
if [[ $tables != 0 ]]; then
  printf 'restore: %s already has %s tables; use an empty database\n' "$container" "$tables" >&2
  exit 1
fi
docker exec -i "$container" pg_restore --single-transaction --no-owner --no-privileges \
  "${connection[@]}" <tennis_web_dev.dump
"${psql[@]}" <"$here/init-reader.sql"
"${psql[@]}" <"$here/init-auth.sql"
counts=$("${psql[@]}" -At -F ' matches=' -c \
  "SELECT (SELECT count(*) FROM tennis_web.accounts), (SELECT count(*) FROM public.match_contexts)")
printf 'restore: ok; accounts=%s\n' "$counts"

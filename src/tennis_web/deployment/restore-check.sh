#!/usr/bin/env bash
# Prove that a backup can be served: restore it into a disposable database, compare its
# migration versions with this code, and start the API on it. Everything is removed at the end.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  printf '%s\n' 'Usage: restore-check.sh BACKUP_DIRECTORY' >&2
  exit 2
fi
backup=$(realpath -e "$1")
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
name="tennis-web-restore-check-$$"
work=$(mktemp -d)
api=''

die() {
  printf 'restore-check: %s\n' "$*" >&2
  exit 1
}

cleanup() {
  local status=$?
  trap - EXIT
  if [[ -n $api ]]; then
    kill "$api" 2>/dev/null || true
    wait "$api" || true
  fi
  if [[ -n $(docker ps --all --quiet --filter "name=^/$name\$") ]]; then
    docker rm --force "$name" >/dev/null || status=1
  fi
  rm -rf -- "$work"
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# Memory only: neither the rows nor a volume reaches the disk.
docker run --detach --name "$name" --label org.tennis-lab.role=tennis-web-restore-check \
  --tmpfs /var/lib/postgresql/data --publish 127.0.0.1::5432 \
  --env POSTGRES_DB=tennis_web_dev --env POSTGRES_USER=tennis_web_builder \
  --env POSTGRES_PASSWORD=tennis_web_builder postgres:17 >/dev/null
for _ in {1..60}; do
  # Initialization listens on the socket only, so ask over TCP.
  ! docker exec "$name" pg_isready -q -h 127.0.0.1 -U tennis_web_builder -d tennis_web_dev || break
  sleep 1
done

query() {
  docker exec -i "$name" psql -X -q -At -v ON_ERROR_STOP=1 -U tennis_web_builder -d tennis_web_dev "$@"
}

versions() {
  query -c "SELECT 'analytics', version_num FROM public.alembic_version
            UNION ALL SELECT 'web', version_num FROM tennis_web.alembic_version ORDER BY 1"
}

SECONDS=0
bash "$root/src/tennis_web/deployment/restore.sh" "$backup" "$name"
restored=$SECONDS
query -c "ALTER ROLE tennis_web_requester PASSWORD 'restore-check'"
saved=$(versions)

address="$(docker port "$name" 5432/tcp)/tennis_web_dev"
if [[ -f "$backup/c16.tar" ]]; then
  mkdir "$work/c16"
  tar -xf "$backup/c16.tar" -C "$work/c16"
  export TENNIS_WEB_C16_DIR="$work/c16"
else
  unset TENNIS_WEB_C16_DIR
fi
unset PYTHONPATH TENNIS_WEB_MEDIA_ROOT TENNIS_WEB_MEDIA_ORIGIN TENNIS_WEB_MEDIA_SECRET
export DATABASE_URL="postgresql+psycopg://tennis_web_builder:tennis_web_builder@$address"
export TENNIS_WEB_ADMIN_DATABASE_URL="$DATABASE_URL"
export TENNIS_WEB_DATABASE_URL="postgresql+psycopg://tennis_web_reader:tennis_web_reader@$address"
export TENNIS_WEB_REQUEST_DATABASE_URL="postgresql+psycopg://tennis_web_requester:restore-check@$address"
export TENNIS_WEB_API_SECRET="restore-check-$name-0123456789abcdef"
python="$root/.venv/bin/python"

cd "$root"
"$python" -m src.tennis_scene.analytics db upgrade
"$python" -m src.tennis_web.backend.admin db upgrade
[[ $(versions) == "$saved" ]] ||
  die "the backup is at ${saved//$'\n'/, } and this code moved it to $(versions | paste -sd ' '); run the deployed release"
"$python" -m src.tennis_web.backend.admin publish-match-list >/dev/null

port=$("$python" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
"$python" -m uvicorn src.tennis_web.backend.app:app --host 127.0.0.1 --port "$port" --no-access-log \
  --log-level warning &
api=$!

http_status() {
  curl --silent --output /dev/null --write-out '%{http_code}' --max-time 10 "http://127.0.0.1:$port$1" || true
}

for _ in {1..60}; do
  kill -0 "$api" 2>/dev/null || die 'the API stopped at start-up'
  health=$(http_status /healthz)
  [[ $health == 000 ]] || break
  sleep 1
done
[[ $health == 200 ]] || die "/healthz returned $health, expected 200"
matches=$(http_status /v0/matches)
[[ $matches == 401 ]] || die "/v0/matches without a token returned $matches, expected 401"

counts=$(query -F ' ' -c "SELECT (SELECT count(*) FROM tennis_web.accounts), (SELECT count(*) FROM public.match_contexts)")
printf 'restore-check: ok; accounts=%s matches=%s; restore %ss, API ready after %ss\n' \
  "${counts% *}" "${counts#* }" "$restored" "$SECONDS"

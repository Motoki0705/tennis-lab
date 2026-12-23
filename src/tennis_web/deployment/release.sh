#!/usr/bin/env bash
# Build, switch and check releases of the production Tennis Web API: production.md.
set -euo pipefail

root="$HOME/.config/tennis-web-production"
units="$HOME/.config/systemd/user"
unit=tennis-web-production-api.service

usage() {
  cat >&2 <<'USAGE'
Usage: release.sh build COMMIT      build releases/<sha> without touching the running API
       release.sh activate SHA      switch to a built release, restart the API and check it
       release.sh rollback          activate the previous release, however often it is run
       release.sh check             check the running API against the active release
       release.sh status            list the releases, newest first
       release.sh prune             delete releases that are neither current nor previous
USAGE
  exit 2
}

die() {
  printf 'release: %s\n' "$*" >&2
  exit 1
}

sync_environment() {
  (
    cd "$1"
    env -u VIRTUAL_ENV -u UV_PROJECT_ENVIRONMENT -u PYTHONPATH \
      uv sync --locked --no-default-groups --only-group web --only-group cpu "${@:2}"
  )
}

build() {
  local repo commit release partial
  repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
  commit=$(git -C "$repo" rev-parse --verify "$1^{commit}")
  release="$root/releases/$commit"
  if [[ -f "$release/SHA256SUMS" ]]; then
    verify_release "$commit"
    printf '%s\n' "$commit"
    return
  fi
  [[ ! -e "$release" ]] || die "$release is an interrupted build; delete it and build again"
  mkdir -p "$root/releases"
  mkdir "$release"
  # The environment holds absolute paths, so it is built in place, not renamed.
  # shellcheck disable=SC2064
  trap "rm -rf -- $(printf '%q' "$release")" EXIT
  git -C "$repo" archive "$commit" src pyproject.toml uv.lock .python-version |
    tar -x -C "$release"
  sync_environment "$release" --compile-bytecode >&2
  sync_environment "$release" --check >&2
  import_release "$release"
  partial=$(mktemp "$root/releases/.sums.XXXXXX")
  (
    cd "$release"
    find . -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum
  ) >"$partial"
  mv -- "$partial" "$release/SHA256SUMS"
  trap - EXIT
  printf '%s\n' "$commit"
}

# Everything production starts, without the settings or the database.
import_release() {
  (
    cd "$1"
    env -u PYTHONPATH -u PYTHONHOME .venv/bin/python -W ignore -c '
import src.tennis_scene.analytics.__main__
import src.tennis_web.backend.admin.__main__
import src.tennis_web.backend.app
'
  )
}

# SHA256SUMS covers regular files only; the import also finds a missing base Python.
verify_release() {
  local release="$root/releases/$1"
  [[ -f "$release/SHA256SUMS" ]] || die "$release is not a completed release"
  (cd "$release" && sha256sum --quiet --strict -c SHA256SUMS) >&2 ||
    die "$release was changed after it was built"
  import_release "$release" >&2 || die "$release cannot be started"
}

api_port() {
  local port
  port=$(sed -n 's/^TENNIS_WEB_API_PORT=//p' "$root/api.env")
  [[ $port =~ ^[0-9]+$ ]] || die "set TENNIS_WEB_API_PORT once in $root/api.env"
  printf '%s\n' "$port"
}

# Release named by the `current` or `previous` link; empty when it was never set.
linked_release() {
  local target
  [[ -e "$root/$1" || -L "$root/$1" ]] || return 0
  target=$(readlink "$root/$1") || die "$root/$1 is not a link"
  [[ $target =~ ^releases/[0-9a-f]{40}$ ]] || die "$root/$1 does not point to releases/<sha>"
  printf '%s\n' "${target#releases/}"
}

point() {
  ln -sfn -- "releases/$2" "$root/.$1.new"
  mv -T -- "$root/.$1.new" "$root/$1"
}

activate() {
  local active previous=
  [[ $1 =~ ^[0-9a-f]{40}$ ]] || die 'activate takes the full commit SHA printed by build'
  active=$(linked_release current)
  # Only a release that has passed `check` is worth returning to.
  if [[ -n $active && $active != "$1" && -f "$root/releases/$active/CHECKED" ]]; then
    previous=$active
  fi
  switch "$1" "$previous"
}

# `previous` stays as it is, so an interrupted rollback can be run again.
rollback() {
  local target
  target=$(linked_release previous)
  [[ -n $target ]] || die 'no previous release'
  switch "$target" ''
}

# Everything that can be refused is refused before the running API is touched.
switch() {
  verify_release "$1"
  api_port >/dev/null
  [[ -z $2 ]] || point previous "$2"
  trap 'explain_failed_switch' EXIT
  point current "$1"
  # The unit files are part of the release. A changed tunnel unit takes effect when
  # the tunnel is next restarted.
  install -D -m 644 -t "$units" -- "$root/releases/$1/src/tennis_web/deployment/systemd/"*.service
  systemctl --user daemon-reload
  systemctl --user restart "$unit"
  check
  trap - EXIT
}

explain_failed_switch() {
  local previous
  previous=$(linked_release previous)
  printf 'release: the switch did not complete\n' >&2
  [[ -z $previous ]] ||
    printf 'release: to return to %s: bash %q rollback\n' "$previous" "${BASH_SOURCE[0]}" >&2
}

# Wait while the server is starting (000) or cannot reach its database yet (503).
http_status() {
  local code deadline=$((SECONDS + 120))
  while
    code=$(curl --silent --output /dev/null --write-out '%{http_code}' --max-time 10 \
      "http://127.0.0.1:$port$1" || true)
    [[ $code == 000 || $code == 503 ]] && ((SECONDS < deadline))
  do
    sleep 1
  done
  printf '%s\n' "$code"
}

check() {
  local active port release status pid python foreign
  active=$(linked_release current)
  [[ -n $active ]] || die 'no active release'
  release=$(readlink -e "$root/releases/$active") || die "$root/releases/$active does not exist"
  port=$(api_port)
  # A child that outlives this script must not keep the lock (fd 9) and block a rollback.
  status=$(exec 9>&-; http_status /healthz)
  [[ $status == 200 ]] || die "/healthz returned $status, expected 200"
  status=$(exec 9>&-; http_status /v0/matches)
  [[ $status == 401 ]] || die "/v0/matches without a token returned $status, expected 401"

  pid=$(systemctl --user show "$unit" --property=MainPID --value)
  [[ $(readlink "/proc/$pid/cwd") == "$release" ]] ||
    die "process $pid does not run from $release"
  if grep -qz '^PYTHONPATH=' "/proc/$pid/environ"; then
    die "process $pid has PYTHONPATH set"
  fi
  python=$(realpath "$release/.venv/bin/python")
  foreign=$(awk -v home="$HOME/" -v env="$release/.venv/" -v base="${python%/bin/*}/" '
    index($6, home) == 1 && index($6, env) != 1 && index($6, base) != 1 { print $6 }
    index($6, env) == 1 { own = 1 }
    END { if (!own) print "no library of the release is loaded" }
  ' "/proc/$pid/maps" | sort -u)
  [[ -z $foreign ]] || die "process $pid uses files outside $release: $foreign"
  touch -- "$release/CHECKED"
  printf 'release: %s is serving (pid %s)\n' "$active" "$pid" >&2
}

status() {
  local current previous name state
  current=$(linked_release current)
  previous=$(linked_release previous)
  printf 'current  %s\nprevious %s\n' "$current" "$previous"
  while IFS= read -r name; do
    state=incomplete
    [[ ! -f "$root/releases/$name/SHA256SUMS" ]] || state=built
    [[ ! -f "$root/releases/$name/CHECKED" ]] || state=checked
    printf '%s %s\n' "$state" "$name"
  done < <(find "$root/releases" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %f\n' | sort -rn | cut -d ' ' -f 2)
}

prune() {
  local current previous release
  current=$(linked_release current)
  previous=$(linked_release previous)
  [[ -n $current ]] || die 'no active release'
  # After a rollback or an interrupted switch, the releases to keep are not known.
  [[ $current != "$previous" ]] || die 'current and previous are the same; activate a release first'
  for release in "$root"/releases/*/; do
    release=$(basename "$release")
    [[ $release != "$current" && $release != "$previous" ]] || continue
    rm -rf -- "$root/releases/$release"
    printf 'deleted %s\n' "$release"
  done
}

command=${1:-}
case "$command:$#" in
  build:2 | activate:2) ;;
  rollback:1 | check:1 | status:1 | prune:1) ;;
  *) usage ;;
esac
[[ -d $root ]] || die "$root does not exist"
if [[ $command != check && $command != status ]]; then
  exec 9>"$root/.release.lock"
  flock --nonblock 9 || die 'another release command is running'
fi
"$command" "${@:2}"

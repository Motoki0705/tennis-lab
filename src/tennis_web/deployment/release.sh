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
       release.sh rollback          activate the previously active release
       release.sh check             check the running API against the active release
       release.sh status            list the releases, newest first
       release.sh prune             delete releases that are neither active nor previous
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
    verify_release "$release"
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
  (
    cd "$release"
    env -u PYTHONPATH -u PYTHONHOME .venv/bin/python -W ignore -c '
import src.tennis_scene.analytics.__main__
import src.tennis_web.backend.admin.__main__
import src.tennis_web.backend.app
'
  )
  partial=$(mktemp "$root/releases/.sums.XXXXXX")
  (
    cd "$release"
    find . -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum
  ) >"$partial"
  mv -- "$partial" "$release/SHA256SUMS"
  trap - EXIT
  printf '%s\n' "$commit"
}

verify_release() {
  [[ -f "$1/SHA256SUMS" ]] || die "$1 is not a completed release"
  (cd "$1" && sha256sum --quiet --strict -c SHA256SUMS) >&2 ||
    die "$1 was changed after it was built"
}

api_port() {
  local port
  port=$(sed -n 's/^TENNIS_WEB_API_PORT=//p' "$root/api.env")
  [[ $port =~ ^[0-9]+$ ]] || die "set TENNIS_WEB_API_PORT once in $root/api.env"
  printf '%s\n' "$port"
}

# Relative target of the `current` or `previous` link; empty when it was never set.
link_target() {
  if [[ -L "$root/$1" ]]; then
    readlink "$root/$1"
  elif [[ -e "$root/$1" ]]; then
    die "$root/$1 is not a link"
  fi
}

point() {
  ln -sfn -- "$2" "$root/.$1.new"
  mv -T -- "$root/.$1.new" "$root/$1"
}

activate() {
  local active target="releases/$1"
  [[ $1 =~ ^[0-9a-f]{40}$ ]] || die 'activate takes the full commit SHA printed by build'
  verify_release "$root/$target"
  api_port >/dev/null
  active=$(link_target current)
  if [[ -n $active && $active != "$target" ]]; then
    point previous "$active"
  fi
  point current "$target"
  # The unit files are part of the release. A changed tunnel unit takes effect when
  # the tunnel is next restarted.
  install -D -m 644 -t "$units" -- "$root/$target/src/tennis_web/deployment/systemd/"*.service
  systemctl --user daemon-reload
  systemctl --user restart "$unit"
  check
}

rollback() {
  local target
  target=$(link_target previous)
  [[ -n $target ]] || die 'no previous release'
  activate "${target#releases/}"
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
  local port release status pid python foreign
  release=$(readlink -e "$root/current") || die 'no active release'
  port=$(api_port)
  status=$(http_status /healthz)
  [[ $status == 200 ]] || die "/healthz returned $status, expected 200"
  status=$(http_status /v0/matches)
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
  printf 'release: %s is serving (pid %s)\n' "${release##*/}" "$pid" >&2
}

status() {
  local name state
  printf 'current  %s\nprevious %s\n' "$(link_target current)" "$(link_target previous)"
  while IFS= read -r name; do
    state=incomplete
    [[ ! -f "$root/releases/$name/SHA256SUMS" ]] || state=built
    printf '%s %s\n' "$state" "$name"
  done < <(find "$root/releases" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %f\n' | sort -rn | cut -d ' ' -f 2)
}

prune() {
  local current previous release
  current=$(link_target current)
  previous=$(link_target previous)
  [[ -n $current ]] || die 'no active release'
  for release in "$root"/releases/*/; do
    release=$(basename "$release")
    [[ "releases/$release" != "$current" && "releases/$release" != "$previous" ]] || continue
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

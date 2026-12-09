#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || (${2:-} != "" && ${2:-} != --prepare) ]]; then
  printf '%s\n' 'Usage: build-match.sh MATCH_DIRECTORY [--prepare]' >&2
  exit 2
fi
match_directory=$(realpath --no-symlinks "$1")
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
exec .venv/bin/python -m src.tennis_scene.analytics.match_build web "$match_directory" "${@:2}"

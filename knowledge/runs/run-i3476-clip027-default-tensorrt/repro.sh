#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(realpath -- "${1:?Pass the scene-installed checkout}")
run_dir=$(realpath -- "${2:?Pass the prepared clip_027 input directory}")
shift 2
cd -- "$repo"
test "$(git rev-parse HEAD)" = d2288989d2cc404d028ae28a04c7f2cdab6f356a
source .spin/scene.env
exec bash "$SCRIPT_DIR/run-video-batch.sh" "$run_dir" "$@"

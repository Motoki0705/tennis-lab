#!/usr/bin/env bash
# Run from the pinned implementation checkout with the inputs set in the environment.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${OUT:?reproduction output directory}
case ${1:-} in
  '') bash "$SCRIPT_DIR/prepare.sh" ;;
  --reuse-contexts) shift ;;
  *) printf 'Usage: repro.sh [--reuse-contexts]\n' >&2; exit 2 ;;
esac
bash "$SCRIPT_DIR/compare.sh" "$@" > "$out/comparison.json"
.venv/bin/python "$SCRIPT_DIR/publish_tables.py" "$out/comparison.json" "$out/tables"

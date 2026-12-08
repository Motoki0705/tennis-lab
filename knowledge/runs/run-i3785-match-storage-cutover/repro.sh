#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ $# -ne 1 ]]; then
  echo "usage: bash knowledge/runs/run-i3785-match-storage-cutover/repro.sh <mirror-mount>" >&2
  exit 2
fi
export PYTHONPATH="$PWD:$PWD/.agents/ops"
export PYTHONDONTWRITEBYTECODE=1
.venv/bin/python "$SCRIPT_DIR/cutover.py" stage1 --mirror-mount "$1"
.venv/bin/python "$SCRIPT_DIR/cutover.py" stage2 --mirror-mount "$1"
.venv/bin/python "$SCRIPT_DIR/audit.py" pose --mirror-mount "$1"
.venv/bin/python "$SCRIPT_DIR/audit.py" aliases --mirror-mount "$1"

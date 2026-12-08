#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
implementation=$(realpath -e -- "${1:?Give the implementation checkout as the first argument}")
cd "$implementation"
test "$(git rev-parse HEAD)" = "$(cat "$SCRIPT_DIR/implementation-head.txt")"
git diff --quiet HEAD --
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1

if [[ "${2:-}" == web ]]; then
  exec bash "$SCRIPT_DIR/verify_web.sh"
fi
if [[ $# -ne 1 ]]; then
  printf '%s\n' 'The optional second argument is web.' >&2
  exit 2
fi

.venv/bin/python "$SCRIPT_DIR/migrate_annotations.py" --check-match
.venv/bin/python "$SCRIPT_DIR/migrate_evaluation.py" --check-match \
  --match data/tennis_multiview/matches/match_001 \
  --release data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6
.venv/bin/python "$SCRIPT_DIR/migrate_visual_hitters.py" --include-rows |
  cmp - "$SCRIPT_DIR/visual-hitter-comparison.json"
printf "%s\n" "Visual hitter receipt: all 111 rows and checksums match."
.venv/bin/python "$SCRIPT_DIR/compare_events.py"

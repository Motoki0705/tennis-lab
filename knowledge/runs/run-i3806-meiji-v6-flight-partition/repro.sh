#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."
recomputed="$(mktemp -d)"
trap 'rm -rf -- "$recomputed"' EXIT
(
  cd "$SCRIPT_DIR/measured"
  sha256sum -c SHA256SUMS.txt
)
.venv/bin/python "$SCRIPT_DIR/summarize_trajectory.py" "$SCRIPT_DIR/measured" --output "$recomputed"
for output in validation-summary.json val-contact-regressions.csv previously-decided-points-held.csv; do
  cmp "$recomputed/$output" "$SCRIPT_DIR/measured/$output"
done
printf '%s\n' '58点、再現率が低下した種類の未対応70行、既決から保留に戻った19点の再集計が一致した。'

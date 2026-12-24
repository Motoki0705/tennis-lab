#!/usr/bin/env bash
# Reads an analytics database that holds s4_geometry.v6 and shot_pose.v1 for the match, and its SceneResult v5 archives.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"

: "${DATABASE_URL:?Set a read-only analytics connection URL}"
MATCH_DIRECTORY="${MATCH_DIRECTORY:-data/tennis_multiview/matches/match_001}"
OUT="${OUT:-outputs/contact-form-study}"
mkdir -p "$OUT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD"

.venv/bin/python "$SCRIPT_DIR/read_contacts.py" --output "$OUT/contacts.json"
.venv/bin/python "$SCRIPT_DIR/measure.py" --match-directory "$MATCH_DIRECTORY" --contacts "$OUT/contacts.json" \
  --output "$OUT/measures.json" --workers "${WORKERS:-4}"
.venv/bin/python "$SCRIPT_DIR/report.py" --match-directory "$MATCH_DIRECTORY" --contacts "$OUT/contacts.json" \
  --measures "$OUT/measures.json" --output "$SCRIPT_DIR/summary.json"

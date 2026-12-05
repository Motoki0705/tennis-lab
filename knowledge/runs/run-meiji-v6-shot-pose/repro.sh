#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"

PY=.venv/bin/python
POSE_OUT="${POSE_OUT:-outputs/shot-pose-research}"
V6_DIR="${V6_DIR:-data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6}"
mkdir -p "$POSE_OUT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1

case "${1:-measure}" in
    measure)
        : "${POSE_RESEARCH_DATABASE_URL:?Set an analytics read-only connection URL}"
        analytics_commit=af34f454dc04741bbc5f25ab0337b3fe4043c244
        analytics_source="$(mktemp -d "$POSE_OUT/.analytics-src.XXXXXXXX")"
        trap 'rm -rf -- "$analytics_source"' EXIT
        git archive "$analytics_commit" src | tar -x -C "$analytics_source"
        export PYTHONPATH="$analytics_source${PYTHONPATH:+:$PYTHONPATH}"
        "$PY" "$SCRIPT_DIR/read_contacts.py" --team-id "${POSE_TEAM_ID:-1}" \
            --match-id "${POSE_MATCH_ID:-1}" --output "$POSE_OUT/contacts.json"
        export PYTHONPATH="$PWD"
        "$PY" "$SCRIPT_DIR/measure.py" --v6-dir "$V6_DIR" --contacts "$POSE_OUT/contacts.json" --output "$POSE_OUT"
        "$PY" "$SCRIPT_DIR/report.py" --shots "$POSE_OUT/shots.json" --output "$POSE_OUT"
        "$PY" "$SCRIPT_DIR/verify.py" --output "$POSE_OUT"
        ;;
    overlays)
        export PYTHONPATH="$PWD"
        "$PY" "$SCRIPT_DIR/overlays.py" --v6-dir "$V6_DIR" --shots "$POSE_OUT/shots.json" --output "$POSE_OUT/overlays"
        ;;
    *)
        echo "Usage: bash repro.sh [measure|overlays]" >&2
        exit 2
        ;;
esac

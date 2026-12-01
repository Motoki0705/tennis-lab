#!/usr/bin/env bash
set -euo pipefail

bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=${TENNIS_REPO:?Set TENNIS_REPO to the implementation checkout}
pilot=${PILOT:?Set PILOT to the retained versioned pilot output}
chunks=${C3_CHUNKS:?Set C3_CHUNKS to the reused C3 chunk dataset}
out=${OUT:?Set OUT to a separate repro output directory}
cd -- "$repo"
expected_head=$(jq -er '.implementation_head' "$bundle/evidence.json")
if [[ "$(git rev-parse HEAD)" != "$expected_head" ]]; then
  git diff --quiet 76febf44e33300b00e360118100b84fbe26e7da9 HEAD -- src uv.lock || {
    echo 'Use the recorded implementation or the source tree merged by PR #2997' >&2
    exit 2
  }
fi
test -z "$(git status --porcelain -- src uv.lock)"
expected_release=$(jq -er '.release_name' "$bundle/evidence.json")
case "$(realpath -m -- "$out")/" in
  "$(realpath -- "$pilot")/"*)
    echo 'Use a separate directory for the reproduced outputs' >&2
    exit 2
    ;;
esac

c3_ball=knowledge/runs/run-i2937-b2-ball-first-pilot
c3_points=knowledge/runs/run-i2937-auto-point-rule-stream
release="$pilot/reconstruction/releases/$expected_release"
check_pin() {
  local expected
  expected=$(jq -er --arg key "$1" '.sha256[$key]' "$bundle/evidence.json")
  printf '%s  %s\n' "$expected" "$2" | sha256sum --check --status
}
check_pin windows "$pilot/windows.json"
check_pin window_dataset "$pilot/window-media/dataset.json"
check_pin manifest "$release/manifest.json"
check_pin identity_links "$release/identity/player_identity_links.json"
check_pin auto_export "$pilot/analytics/data.json"
check_pin statistics "$pilot/analytics/metrics.json"
check_pin evaluation "$pilot/evaluation.json"
check_pin c3_chunk_dataset "$chunks/dataset.json"
check_pin c3_chunk_export "$c3_ball/export.json"
check_pin coverage_reference "$c3_ball/reference.json"

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p -- "$out"
.venv/bin/python -B "$bundle/evaluate.py" \
  --reference "$c3_ball/reference.json" --windows "$pilot/windows.json" \
  --auto "$pilot/analytics/data.json" --c3-reference-dir "$c3_points" \
  --terminal-gt data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v1.json \
  --metrics "$pilot/analytics/metrics.json" \
  --manifest-sha256 "$(jq -er '.sha256.manifest' "$bundle/evidence.json")" \
  --output "$out/evaluation.json"
cmp -- "$bundle/evaluation.json" "$out/evaluation.json"

.venv/bin/python -B "$bundle/extrapolate.py" \
  --pilot "$pilot" --reused-chunks "$chunks" \
  --c3-chunk-export "$c3_ball/export.json" --output "$out/extrapolation.json"
recorded=$(jq -Sc 'del(.outputs_available_bytes)' "$bundle/extrapolation.json")
replayed=$(jq -Sc 'del(.outputs_available_bytes)' "$out/extrapolation.json")
test "$recorded" = "$replayed"
echo 'Evaluation and extrapolation verified'

#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=${TENNIS_REPO:?Set TENNIS_REPO to the implementation checkout}
evidence=${DETECTOR_EVIDENCE:?Set DETECTOR_EVIDENCE to the node 112 replay directory}
pilot=${C3_PILOT:?Set C3_PILOT to the C3 pilot directory with dataset and ball stores}
reference=${C3_REFERENCE:?Set C3_REFERENCE to the pinned C3 reference.json}
alignment=${FIXED_ALIGNMENT:?Set FIXED_ALIGNMENT to the pinned fixed camera descriptor}
out=${OUT:?Set OUT to a versioned directory under the implementation checkout outputs}
cd -- "$repo"
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p -- "$out"
expected=$(jq -er .reference_sha256 "$SCRIPT_DIR/summary.json")
printf '%s  %s\n' "$expected" "$reference" | sha256sum --check --status
run=(.venv/bin/python -B -u "$SCRIPT_DIR/tune.py" \
  --dataset data/tennis_multiview/processed/meiji_4cam/dataset --checkpoints ckpt \
  --evidence "$evidence" --pilot-dataset "$pilot/dataset" --pilot-ball "$pilot/ball" \
  --reference "$reference" --alignment "$alignment" --output "$out")
"${run[@]}"
cmp -- "$out/selection.json" "$SCRIPT_DIR/selection.json"
"${run[@]}" --test-only
for skip_time in "$out/test-coverage.json" "$SCRIPT_DIR/test-coverage.json"; do
  jq -Sc 'del(.wall_seconds)' "$skip_time"
done | awk 'NR==1 {expected=$0} NR==2 && $0!=expected {exit 1}'

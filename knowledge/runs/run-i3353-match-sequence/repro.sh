#!/usr/bin/env bash
set -euo pipefail

phase=${1:?Specify development or final}
out=${2:?Specify a new output directory}
inputs=${3:?Specify the directory with the two pinned C16 candidate JSONs}
case "$phase" in
  development|final) ;;
  *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac
test -f "$inputs/match-default.json"
test -f "$inputs/gt-id.json"
mkdir -- "$out"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

evaluate() {
  local boundaries=$1 opening=$2 identity=$3 player_file=$4
  local report="$out/$boundaries-$opening-$identity.json"
  local -a flags=(
    --scope "$phase" --boundaries "$boundaries" --opening "$opening"
    --identity "$identity" --players "$inputs/$player_file"
  )
  .venv/bin/python knowledge/runs/run-i3353-match-sequence/compare.py "${flags[@]}" > "$report.partial"
  mv -- "$report.partial" "$report"
  echo "Saved $report"
}

evaluate observed unknown match_default match-default.json
if [[ "$phase" == final ]]; then
  evaluate observed c2 match_default match-default.json
  evaluate oracle_clip c2 match_default match-default.json
  evaluate observed unknown gt_id gt-id.json
  evaluate observed c2 gt_id gt-id.json
  evaluate oracle_clip c2 gt_id gt-id.json
fi

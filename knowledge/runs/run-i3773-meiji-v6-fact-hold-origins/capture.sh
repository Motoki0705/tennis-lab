#!/usr/bin/env bash
set -euo pipefail
: "${DATA_ROOT:?}" "${OUT:?}" "${DATABASE_URL_REVIEWED_V6:?}" "${DATABASE_URL_AUTO_V6:?}"
repo=$PWD
phase=$1
source_dir=$2
mkdir -p "$OUT/$phase"
export PGOPTIONS='-c default_transaction_read_only=on'
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
manifest=24d1c297f9a5e37a9eee461264036a31f0029fc4b1dbbc68bc3993c6a401c955
: "${V6_GT_SHA256:?Composed GT digest recorded by both GT imports}"
terminal_gt="$V6_GT_SHA256"
hitter_pin=6d43d84a77379d11b8d890b3ea310c12a0163dd0c035fc6e931a56345891acd2
release="$DATA_ROOT/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6"
hitter="$repo/knowledge/runs/run-i3276-meiji-v6-analytics/hitter-reference-v6.csv"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
py="$repo/.venv/bin/python"
cd "$source_dir"
export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
cli=("$py" -m src.tennis_scene.analytics facts)
for mode in "${@:3}"; do
    export DATABASE_URL="$DATABASE_URL_REVIEWED_V6" FACTS_REFERENCE_DATABASE_URL="$DATABASE_URL_AUTO_V6"
    config=(--statistics-mode reviewed_sequence)
    if [[ $mode == auto ]]; then
        export DATABASE_URL="$DATABASE_URL_AUTO_V6"
        unset FACTS_REFERENCE_DATABASE_URL
        config=()
    fi
    scope=(--match-context 1 --owner-team 1 "${config[@]}" --terminal-gt-sha256 "$terminal_gt")
    stem="$OUT/$phase/$mode"
    audit=("${cli[@]}" audit "${scope[@]}" --reference-match-context 2 --benchmark "$release"
        --manifest-sha256 "$manifest" --data-root "$DATA_ROOT"
        --hitter-reference "$hitter" --hitter-reference-sha256 "$hitter_pin")
    "${cli[@]}" export "${scope[@]}" > "$stem-facts.json"
    scenes=()
    if [[ $phase == after ]]; then
        scenes=(--scenes-output "$stem-scenes.json")
    fi
    "${audit[@]}" "${scenes[@]}" > "$stem-audit.json"
    "${cli[@]}" policy derive --audit "$stem-audit.json" --output "$stem-policy.json"
    policy="$OUT/before/$mode-policy.json"
    for reading in strict teacher practical; do
        "${cli[@]}" read "${scope[@]}" --mode "$reading" --policy "$policy" > "$stem-$reading.json"
    done
    "$py" "$script_dir/measure.py" "$mode" "$policy" "$terminal_gt" "$stem-statistics.json"
    if [[ $phase == after ]]; then
        "${audit[@]}" --scenes-output "$stem-scenes-replay.json" > "$stem-audit-replay.json"
        cmp "$stem-scenes.json" "$stem-scenes-replay.json"
        cmp "$stem-audit.json" "$stem-audit-replay.json"
    fi
done

#!/usr/bin/env bash
# beginning.sh OUTPUT START.json|- C_RUN_ID CONDITION=RUN_ID [CONDITION=RUN_ID ...]
# How the first of these trainings begins, beside E035 (C). The others are for the record.
# START.json is that of selfcorrect/start.py, which D and E need. Reads the first 3,000
# lines of every log on meiji-ia, and changes nothing there.
set -euo pipefail
run_id='^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}$'
[[ $# -ge 4 && $3 =~ $run_id ]] || { sed -n '2,5p' "$0" >&2; exit 2; }
output=$1 start=$2 first=$3
shift 3
for pair in "$@"; do
    [[ ${pair%%=*} =~ ^(e035-selfcorrect|e036-[abde])$ && ${pair#*=} =~ $run_id ]] || exit 2
done
mkdir -p "$output"

take() { # CONDITION RUN_ID FILE
    ssh -o BatchMode=yes -o ConnectTimeout=10 meiji-ia bash -s -- "$1" "$2" > "$3.gz" <<'REMOTE'
set -euo pipefail
shopt -s nullglob
# Trained alone, or beside another condition.
found=("${RUNS_OF:-/hpc_share/$USER}"/*/runs/"$2"/result-files/{,"$1"/}logs/version_0/metrics.jsonl)
[[ ${#found[@]} == 1 ]] || { echo "$1 of $2: ${#found[@]} logs" >&2; exit 1; }
head -n 3000 "${found[0]}" | gzip
REMOTE
    gzip -dc "$3.gz" > "$3"
    rm "$3.gz"
}

take e035-selfcorrect "$first" "$output/first.jsonl"
logs=()
for pair in "$@"; do
    log=$output/${pair%%=*}-${pair#*=}.jsonl
    take "${pair%%=*}" "${pair#*=}" "$log"
    logs+=("${pair%%=*}=$log")
done
options=()
if [[ $start != - ]]; then options=(--start "$start"); fi
"${PYTHON:-.venv/bin/python}" -m src.tasks.mono_scene_fm.selfcorrect.beginning "${logs[@]}" \
    --first "$output/first.jsonl" "${options[@]}" --output "$output/beginning.json"

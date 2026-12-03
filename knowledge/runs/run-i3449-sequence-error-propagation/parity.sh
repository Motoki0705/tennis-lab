#!/usr/bin/env bash
# Run the pre-measurement checks with a fresh dedicated PostgreSQL project.
set -euo pipefail
export C23_OVERLAY=${1:?absolute locked dependency overlay}
meiji=${2:?Meiji dataset root}
players=${3:?fixed C16 match-default.json}
review=${4:?C21 review directory with audit and meiji}
output=${5:?new output directory}
project=${6:?dedicated Docker Compose project}
export PYTHONPATH="$PWD:$C23_OVERLAY"
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export POSTGRES_PORT=0 POSTGRES_DB=tennis_analytics POSTGRES_USER=tennis_analytics POSTGRES_PASSWORD=tennis_analytics
run=knowledge/runs/run-i3449-sequence-error-propagation
parity_args=(
    --meiji "$meiji"
    --players "$players"
    --fixed-c18 "$review/audit/c18-observed-facts.json"
    --fixed-statistics "$review/meiji/statistics.json"
    --output "$output"
    --compose-project "$project"
)
shift 6
timeout_seconds=21600
start_database=true
case "$#:${1-}" in
    0:)
        entry=("$run/control_parity.py" parity)
        ;;
    *:--resume-c15)
        shift
        start_database=false
        entry=("$run/resume_c15.py")
        parity_args+=("$@")
        ;;
    *:--rebuild-c15)
        if [[ $# -ne 3 || ! $3 =~ ^[0-9]{1,5}$ ]]; then
            printf '%s\n' 'Expected --rebuild-c15 SAVED_CONTROLS PRIOR_WALL_SECONDS (integer)' >&2
            exit 2
        fi
        spent=$((10#$3))
        timeout_seconds=$((timeout_seconds - spent))
        if ((timeout_seconds <= 0)); then
            printf '%s\n' 'No remaining execution budget' >&2
            exit 2
        fi
        entry=("$run/resume_c15.py")
        parity_args+=(--rebuild --saved-controls "$2" --prior-wall-seconds "$spent")
        ;;
    *)
        printf '%s\n' 'Expected --resume-c15 or --rebuild-c15 after the six control arguments' >&2
        exit 2
        ;;
esac
if "$start_database"; then
    docker compose --project-name "$project" up -d --wait
fi
address=$(docker compose --project-name "$project" port postgres 5432)
export DATABASE_URL="postgresql+psycopg://${POSTGRES_USER}:${POSTGRES_PASSWORD}@${address}/${POSTGRES_DB}"
exec timeout "$timeout_seconds" .venv/bin/python -B "${entry[@]}" "${parity_args[@]}"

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
docker compose --project-name "$project" up -d --wait
address=$(docker compose --project-name "$project" port postgres 5432)
export DATABASE_URL="postgresql+psycopg://${POSTGRES_USER}:${POSTGRES_PASSWORD}@${address}/${POSTGRES_DB}"
run=knowledge/runs/run-i3449-sequence-error-propagation
parity_args=(
    --meiji "$meiji"
    --players "$players"
    --fixed-c18 "$review/audit/c18-observed-facts.json"
    --fixed-statistics "$review/meiji/statistics.json"
    --output "$output"
    --compose-project "$project"
)
exec timeout 21600 .venv/bin/python -B "$run/control_parity.py" parity "${parity_args[@]}"

#!/usr/bin/env bash
# Run the score-free replay inside its dedicated PostgreSQL project.
set -euo pipefail
phase=${1:?preflight, development, or recover}
c23_overlay=${2:?locked dependency overlay}
project=${3:?new dedicated Docker Compose project}
shift 3
run=knowledge/runs/run-i3449-sequence-error-propagation
c22=knowledge/runs/run-meiji-v6-error-propagation
c17=knowledge/runs/run-meiji-v6-error-propagation-pilot
export PYTHONPATH="$PWD:$c23_overlay:$PWD/$c22:$PWD/$c17"
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export POSTGRES_PORT=0 POSTGRES_DB=tennis_analytics POSTGRES_USER=tennis_analytics POSTGRES_PASSWORD=tennis_analytics
docker compose --project-name "$project" up -d --wait
address=$(docker compose --project-name "$project" port postgres 5432)
export DATABASE_URL="postgresql+psycopg://${POSTGRES_USER}:${POSTGRES_PASSWORD}@${address}/${POSTGRES_DB}"
exec .venv/bin/python -B -u "$run/replay_conditions.py" "$phase" --compose-project "$project" "$@"

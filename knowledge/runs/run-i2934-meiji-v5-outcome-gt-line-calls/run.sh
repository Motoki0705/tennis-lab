#!/bin/bash
# Run from the repository root against an empty PostgreSQL 17 database.
# DATABASE_URL names that database; PYTHONPATH must provide the uv.lock-pinned
# sqlalchemy, psycopg and alembic. The baseline is the #2919 audit output
# directory that holds gen-first.json.
set -euo pipefail
: "${DATABASE_URL:?}" "${BASELINE:?}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python knowledge/runs/run-i2934-meiji-v5-outcome-gt-line-calls/audit.py \
  --output outputs/audit-2934 --baseline "$BASELINE"

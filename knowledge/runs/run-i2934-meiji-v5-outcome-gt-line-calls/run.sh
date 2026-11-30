#!/bin/bash
# Run from the implementation checkout root against an empty PostgreSQL 17 database.
# DATABASE_URL names that database; PYTHONPATH must provide the uv.lock-pinned
# sqlalchemy, psycopg and alembic. The baseline is the #2919 audit output
# directory that holds gen-first.json.
set -euo pipefail
: "${DATABASE_URL:?}" "${BASELINE:?}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
.venv/bin/python "$SCRIPT_DIR/audit.py" --output "${AUDIT_OUTPUT_DIR:-outputs/audit-2934}" --baseline "$BASELINE"

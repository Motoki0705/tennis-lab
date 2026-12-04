#!/usr/bin/env bash
# Run from the repository root at the pinned code HEAD, using PostgreSQL 17.
set -euo pipefail
umask 077
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$PWD:$PWD/knowledge/runs/run-meiji-v6-error-propagation-pilot${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
phase=${1:?choose plan, overlap, overlap-resume, development, assess-development, confirmation or score-confirmation}
case "$phase" in
  plan) exec .venv/bin/python -B "$SCRIPT_DIR/replay.py" plan ;;
  overlap|overlap-resume|development|assess-development|confirmation|score-confirmation) ;;
  *) printf 'Unknown replay phase %s\n' "$phase" >&2; exit 2 ;;
esac
: "${C22_OUTPUT:?}" "${C22_CODE_HEAD:?}" "${C22_REPRO_COMMIT:?}" "${DATA_ROOT:?}"
: "${PG_CONTAINER:?}" "${PGUSER:?}" "${C22_DATABASE_PREFIX:?}"
exec 9>"$C22_OUTPUT/replay.lock"
flock -n 9
export C22_STARTED_NS
C22_STARTED_NS=$(.venv/bin/python -B -c 'import time; print(time.monotonic_ns())')
export PGDATABASE=c22_development
if [[ "$phase" == confirmation || "$phase" == score-confirmation ]]; then
  cmp "$SCRIPT_DIR/freeze.json" <(git show "$C22_REPRO_COMMIT:knowledge/runs/run-meiji-v6-error-propagation/freeze.json")
  export PGDATABASE=c22_confirmation
fi
export DATABASE_URL="$C22_DATABASE_PREFIX/$PGDATABASE"
psql_c22() {
  docker exec -i "$PG_CONTAINER" psql -X -qAt -v ON_ERROR_STOP=1 -U "$PGUSER" -d "$PGDATABASE" "$@"
}
if [[ "$phase" == overlap || "$phase" == overlap-resume ]]; then
  : "${C22_C17_ARCHIVE:?}" "${C22_C17_DATABASE_URL:?}"
  export C22_REFERENCE_DATABASE_URL="$C22_DATABASE_PREFIX/c22_control"
fi
if [[ "$phase" == assess-development || "$phase" == score-confirmation ]]; then
  export C22_REFERENCE_DATABASE_URL="$C22_DATABASE_PREFIX/c22_control"
fi
if [[ "$phase" == confirmation ]]; then
  [[ ! -e "$C22_OUTPUT/confirmation" ]]
fi
if [[ "$phase" == overlap || "$phase" == confirmation ]]; then
  docker exec "$PG_CONTAINER" createdb -U "$PGUSER" --template=template0 "$PGDATABASE"
  .venv/bin/python -B -m src.tennis_scene.analytics db upgrade
  OWNER=$(psql_c22 <<'SQL'
WITH org AS (
  INSERT INTO organizations (slug, name) VALUES ('meiji-c22', 'Meiji C22') RETURNING id
)
INSERT INTO teams (organization_id, slug, name)
SELECT id, 'meiji-c22', 'Meiji C22' FROM org RETURNING id;
SQL
)
else
  OWNER=$(psql_c22 -c "SELECT id FROM teams WHERE slug = 'meiji-c22'")
fi
export OWNER
[[ "$OWNER" =~ ^[1-9][0-9]*$ ]]
if [[ "$phase" == confirmation || "$phase" == score-confirmation ]]; then
  .venv/bin/python -B - "$SCRIPT_DIR/freeze.json" "$(psql_c22 -c 'SHOW server_version')" \
    "$(psql_c22 -c 'SELECT version_num FROM alembic_version')" <<'PY'
import json
import sys
from pathlib import Path

freeze = json.loads(Path(sys.argv[1]).read_bytes())
if (freeze["postgres_version"], freeze["migration"]) != tuple(sys.argv[2:]):
    raise ValueError("PostgreSQL and migration versions differ from the confirmation freeze")
PY
fi
assessment_precheck_wall=${C22_ASSESSMENT_PRECHECK_SECONDS:-0}
remaining_seconds=$(.venv/bin/python -B - "$C22_OUTPUT" "$phase" "$SCRIPT_DIR" "$assessment_precheck_wall" <<'PY'
import json
import math
import os
import sys
import time
from pathlib import Path

path = Path(sys.argv[1])
ledger = path / "budget.jsonl"
if ledger.exists():
    prior = json.loads(ledger.read_text().splitlines()[-1])
else:
    prior = json.loads((path / "c14-control/receipt.json").read_bytes())
startup = (time.monotonic_ns() - int(os.environ["C22_STARTED_NS"])) / 1e9
elapsed = prior["cumulative_wall_seconds"]
if sys.argv[2] == "overlap-resume":
    recovery = json.loads((Path(sys.argv[3]) / "overlap-recovery.json").read_bytes())
    elapsed = max(elapsed, recovery["prior_wall_seconds"])
if sys.argv[2] == "assess-development":
    precheck_wall = float(sys.argv[4])
    if not math.isfinite(precheck_wall) or precheck_wall < 0:
        raise ValueError("Invalid assessment precheck duration")
    elapsed += precheck_wall
if sys.argv[2] == "confirmation":
    frozen = json.loads((Path(sys.argv[3]) / "freeze.json").read_bytes())
    elapsed = frozen["budget_before_replay"]["cumulative_wall_seconds"]
if sys.argv[2] == "score-confirmation":
    verified = json.loads((path / "confirmation-replay.json").read_bytes())
    elapsed = verified["resources"]["cumulative_wall_seconds"]
print(math.floor(10800 - elapsed - startup))
PY
)
(( remaining_seconds > 0 ))
if [[ "$phase" == assess-development ]]; then
  exec timeout --foreground --kill-after=5s "$remaining_seconds" \
    .venv/bin/python -B "$SCRIPT_DIR/assess.py" --output "$C22_OUTPUT/development-assessment" \
      --precheck-wall-seconds "$assessment_precheck_wall"
fi
if [[ "$phase" == score-confirmation ]]; then
  exec timeout --foreground --kill-after=5s "$remaining_seconds" \
    .venv/bin/python -B "$SCRIPT_DIR/score_confirmation.py"
fi
exec timeout --foreground --kill-after=10s "$remaining_seconds" \
  .venv/bin/python -B "$SCRIPT_DIR/replay.py" "$phase"

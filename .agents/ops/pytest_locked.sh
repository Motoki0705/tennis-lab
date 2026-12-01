#!/usr/bin/env bash
# Share CPU and memory reservations across local pytest entrypoints.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
python="$repo_root/.venv/bin/python"
if [[ ! -x "$python" ]]; then
  echo "pytest_locked: repository .venv/bin/python is missing or not executable" >&2
  exit 2
fi
cd -- "$repo_root"
# The pinned review shim enters its own bounded cgroup through the venv launcher.
if [[ "${TL_REVIEW_ISOLATED_PYTEST:-}" == 1 ]]; then
  exec "$python" -m pytest -n 4 "$@"
fi
exec "$python" -IB -c '
import sys
ops_directory = sys.argv.pop(1)
sys.path.insert(0, ops_directory)
from lib.local_pytest import exec_pytest
raise SystemExit(exec_pytest(sys.argv[1], sys.argv[2:], ops_directory=ops_directory))
' "$repo_root/.agents/ops" "$python" "$@"

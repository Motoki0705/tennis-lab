#!/usr/bin/env bash
# Run a control script on Python 3.10+, which the host's python3 may not be.
set -euo pipefail
umask 077
script=$1
shift
python_bin="${TENNIS_MEIJI_IA_SUPERVISOR_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
    if command -v python3 >/dev/null 2>&1 \
        && python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
        python_bin="python3"
    elif [[ -n "${TENNIS_MEIJI_IA_ROOT:-}" && -x "$TENNIS_MEIJI_IA_ROOT/venv/bin/python" ]]; then
        python_bin="$TENNIS_MEIJI_IA_ROOT/venv/bin/python"
    else
        message="$script requires Python 3.10+: the host's python3 is older and this root has no venv/bin/python"
        echo "meiji-ia: $message" >&2
        echo "{\"reason\": \"environment_missing\", \"detail\": \"$message\"}"
        exit 2
    fi
fi
# Exec replaces Bash so SIGINT and SIGTERM from LSF reach the supervisor.
exec "$python_bin" -Es "$(dirname -- "$0")/$script" "$@"

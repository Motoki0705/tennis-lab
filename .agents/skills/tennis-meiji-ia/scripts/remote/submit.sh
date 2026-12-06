#!/usr/bin/env bash
# Use the host Python for the control plane, independently of the GPU venv.
set -euo pipefail
umask 077
python_bin="${TENNIS_MEIJI_IA_SUPERVISOR_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
    if command -v python3 >/dev/null 2>&1 \
        && python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
        python_bin="python3"
    elif [[ -n "${TENNIS_MEIJI_IA_ROOT:-}" && -x "$TENNIS_MEIJI_IA_ROOT/venv/bin/python" ]]; then
        python_bin="$TENNIS_MEIJI_IA_ROOT/venv/bin/python"
    else
        echo "meiji-ia: submit requires Python 3.10+ (host python3 is too old and \$TENNIS_MEIJI_IA_ROOT/venv/bin/python is missing)" >&2
        exit 2
    fi
fi
exec "$python_bin" -Es "$(dirname -- "$0")/submission.py" submit "$@"

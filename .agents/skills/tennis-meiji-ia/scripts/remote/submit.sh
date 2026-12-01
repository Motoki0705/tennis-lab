#!/usr/bin/env bash
# Use the host Python for the control plane, independently of the GPU venv.
set -euo pipefail
umask 077
exec python3 -Es "$(dirname -- "$0")/submission.py" submit "$@"

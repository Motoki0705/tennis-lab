#!/usr/bin/env bash
set -euo pipefail
umask 077
# Exec replaces Bash so SIGINT and SIGTERM from LSF reach the supervisor.
exec python3 -Es "$(dirname -- "$0")/lsf_job.py" "$@"

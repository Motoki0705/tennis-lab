#!/usr/bin/env bash
# The supervisor now uploads the result files itself. Kept for the job scripts of #4759 and #4891.
set -euo pipefail

: "${TENNIS_MEIJI_IA_OUTPUT_DIR:?}" "${TENNIS_MEIJI_IA_DRIVE_OUTPUTS:?}"
if (($# == 0)); then
    printf 'Usage: run_with_outputs.sh <command> [arguments...]\n' >&2
    exit 2
fi

"$@"
exec rclone copy --checksum --no-traverse \
    "$TENNIS_MEIJI_IA_OUTPUT_DIR" "$TENNIS_MEIJI_IA_DRIVE_OUTPUTS"

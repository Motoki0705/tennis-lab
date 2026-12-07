#!/usr/bin/env bash
# Run from the implementation checkout with the experiment bundle available.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec bash "$SCRIPT_DIR/repro-line.sh" final

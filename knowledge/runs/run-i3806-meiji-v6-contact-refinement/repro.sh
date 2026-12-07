#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."
(
  cd "$SCRIPT_DIR/measured"
  sha256sum -c SHA256SUMS.txt
)
.venv/bin/python "$SCRIPT_DIR/verify.py" "$SCRIPT_DIR/measured"

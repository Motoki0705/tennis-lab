#!/usr/bin/env bash
# Rebuild the tables from the stored one-time test scoring outputs and compare digests.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
cp "$SCRIPT_DIR"/measured/*-audit-groups.json "$SCRIPT_DIR"/measured/*-policy-comparison.json \
    "$SCRIPT_DIR"/measured/*-policy.json "$work"/
.venv/bin/python "$SCRIPT_DIR/tables.py" "$work"
(
    cd "$work"
    sha256sum --check --quiet "$SCRIPT_DIR/measured/SHA256SUMS.txt"
)

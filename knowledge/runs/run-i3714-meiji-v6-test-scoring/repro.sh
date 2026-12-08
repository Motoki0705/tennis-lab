#!/usr/bin/env bash
# Rebuild the tables from the stored one-time test scoring outputs and compare digests.
set -euo pipefail
run_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
cp "$run_dir"/measured/*-audit.json "$run_dir"/measured/*-policy-comparison.json \
    "$run_dir"/measured/*-policy.json "$work"/
.venv/bin/python "$run_dir/tables.py" "$work"
(
    cd "$work"
    sha256sum --check --quiet "$run_dir/measured/SHA256SUMS.txt"
)

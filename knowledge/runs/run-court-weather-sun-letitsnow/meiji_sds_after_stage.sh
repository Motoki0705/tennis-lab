#!/usr/bin/env bash
# Check the production CPU result before starting an A100 SDS pilot.
set -euo pipefail
work=$(realpath -e "$1")
stage=$(realpath -e "$2")
manifest_sha=$3
effect=$4
case "$effect" in rain|fog) ;; *) exit 2 ;; esac

python3 - "$stage" "$manifest_sha" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

stage = Path(sys.argv[1])
transfer = stage / "inputs" / "transfer.sha256"
payload = transfer.read_bytes()
if hashlib.sha256(payload).hexdigest() != sys.argv[2]:
    raise SystemExit("The production transfer manifest changed")
pins = {path: digest for digest, path in (line.split("  ", 1) for line in payload.decode().splitlines())}
for effect in ("rain", "fog"):
    result = json.loads((stage / f"preflight-{effect}.json").read_text())
    expected = {
        "effect": effect,
        "frames": 9,
        "width": 720,
        "height": 480,
        "updates": 1000,
        "clip_start": 491,
        "cfg_execution": "batch",
        "tracks_sha256": pins[f"mpm-{effect}/manifest.json"],
        "views_sha256": pins["sds-inputs/views.json"],
    }
    if result["event"] != "sds_input_preflight" or result["view_count"] != 429:
        raise SystemExit(f"Missing the production CPU preflight for {effect}")
    if any(result["plan"].get(key) != value for key, value in expected.items()):
        raise SystemExit(f"The production CPU preflight changed for {effect}")
PY
exec bash "$stage/inputs/meiji_sds_smoke.sh" "$work" "$stage/inputs" "$manifest_sha" "$effect" 3 491

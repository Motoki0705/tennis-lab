#!/usr/bin/env bash
# Submit from the extraction host. LSF spools the job text, including the commit.
set -euo pipefail
umask 077
if [[ $# != 2 || ! $1 =~ ^(plan|submit)$ || ! $2 =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]]; then
    echo 'usage: bash save_features.sh plan|submit VERSION' >&2
    exit 2
fi
root=${TENNIS_MEIJI_IA_ROOT:-/hpc_share/$USER/qwen4-4891}
commit=$(git rev-parse HEAD)
host=$(hostname -s)
command=(bsub -q cpu -n 1 -m "$host" -J "save-$2" -o "$root/save-$2.%J.log")

job() {
    printf '#!/bin/bash\nset -euo pipefail\numask 077\n'
    printf 'export TENNIS_MEIJI_IA_ROOT=%q\nversion=%q\ncheckout=%q\ncommit=%q\n' "$root" "$1" "$PWD" "$commit"
    cat <<'JOB'
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
code=$(mktemp -d "${TMPDIR:-/tmp}/save-features.XXXXXXXX")
trap 'rm -rf -- "$code"' EXIT
git -C "$checkout" archive "$commit" -- src .agents/skills/tennis-drive/scripts \
    .agents/skills/tennis-meiji-ia/scripts/remote/env.sh | tar -x -C "$code"
cd "$code"
source .agents/skills/tennis-meiji-ia/scripts/remote/env.sh --job
export RCLONE_CONFIG="$HOME/.config/tennis-lab/rclone-drive.conf"

digest=$(python - "$TENNIS_MEIJI_IA_ROOT/runs" "$version" <<'PY'
import json
import sys
from pathlib import Path

_, runs, version = sys.argv
matches = []
for path in Path(runs).glob("*/result-files/summary.json"):
    status = path.parents[1] / "record/status.json"
    if not status.is_file() or json.loads(status.read_text()).get("state") != "completed":
        continue
    doc = json.loads(path.read_text())
    if doc.get("stage") == "all" and doc.get("identity", {}).get("version") == version:
        matches.append(doc["manifest_sha256"])
if len(matches) != 1:
    sys.exit(f"Expected one completed all run for {version}, found {len(matches)}")
print(matches[0])
PY
)
[[ $digest =~ ^[0-9a-f]{64}$ ]] || { echo 'Invalid manifest_sha256' >&2; exit 1; }
echo "version=$version commit=$commit manifest_sha256=$digest"
origin="/var/tmp/$USER/mono_scene_fm_features/$version"
share="/hpc_share/$USER/data/mono_scene_fm_features/$version"
transfer=(python -m src.tasks.mono_scene_fm.features.transfer --data "/hpc_share/$USER/data/4891-match001-v1")
"${transfer[@]}" copy-features all "$origin" "$share" "$digest"
"${transfer[@]}" verify-features "$share" "$digest"
python .agents/skills/tennis-drive/scripts/drive.py --timeout-seconds 14400 \
    upload "$share" "outputs/mono_scene_fm/features/$version" --verify
JOB
}

if [[ $1 == plan ]]; then
    printf '%q ' "${command[@]}"
    echo "<<'LSF_JOB'"
    job "$2"
    echo LSF_JOB
else
    git diff --quiet HEAD --
    job "$2" | "${command[@]}"
fi

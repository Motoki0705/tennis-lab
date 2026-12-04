#!/usr/bin/env bash
set -euo pipefail
run_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
vendor=$(realpath "$1")
stage=$(realpath "$2")
shift 2
: "${TENNIS_RUN_ID:?Enqueue this command through the training queue}"
: "${TENNIS_REPRO_DIR:?Training queue must provide its reproduction directory}"
mkdir -p "$stage"
source_dir="$vendor/source"
python="$vendor/.venv/bin/python"
test -x "$python"
test -z "$(git -C "$source_dir" status --porcelain --untracked-files=normal)"
S2_FORK_COMMIT=$(git -C "$source_dir" rev-parse HEAD)
export S2_FORK_COMMIT
"$python" - "$run_dir/vendor.json" "$S2_FORK_COMMIT" <<'PYTHON'
import json
import sys

with open(sys.argv[1]) as spec:
    if json.load(spec)["fork"]["commit"] != sys.argv[2]:
        raise SystemExit("R3DG checkout differs from the tennis-lab pin")
PYTHON
printf '%s\n' "$S2_FORK_COMMIT" > "$stage/fork-head.txt"
export TORCH_EXTENSIONS_DIR="$vendor/torch-extensions"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PATH="/usr/lib/wsl/lib:$PATH"
command -v nvidia-smi >/dev/null
printf '%s\n' "$stage" > "$TENNIS_REPRO_DIR/output_dir.txt"
stdbuf -oL nvidia-smi -i 0 --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -l 5 > "$stage/nvidia-smi.csv" &
sampler=$!
cleanup() {
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true
}
trap cleanup EXIT
cd "$source_dir"
if [[ "$1" == b00-smoke ]]; then
    shift
    timeout --foreground --signal=TERM --kill-after=5s 14m bash "$run_dir/b00_smoke.sh" "$python" "$stage" "$@"
elif [[ "$1" == production ]]; then
    shift
    timeout --foreground --signal=TERM --kill-after=5s 56m "$python" -m tennis_s2 "$@"
else
    timeout --foreground --signal=TERM --kill-after=5s 14m "$python" -m tennis_s2 "$@"
fi

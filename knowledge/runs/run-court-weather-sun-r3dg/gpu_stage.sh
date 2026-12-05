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
pin_key=fork
native=''
wheel_dir=''
if [[ "$1" == density-fit ]]; then
    source_dir="$vendor/density-diagnostic/source"
    pin_key=density_diagnostic
    export PYTHONPATH="$source_dir"
elif [[ "$1" == density-retrain ]]; then
    source_dir="$vendor/density-retrain/source"
    pin_key=density_retrain
    export PYTHONPATH="$source_dir"
elif [[ "$1" == direct-sun-v2 || "$1" == receiver-sun || "$1" == geometry-comparison || "$1" == capture-psnr || "$1" == density-psnr ]]; then
    diagnostic="$vendor/direct-sun-v2"
    source_dir="$diagnostic/source"
    pin_key=direct_sun_v2
    native=$(< "$diagnostic/native-ready.txt")
    [[ "$native" =~ ^[0-9a-f]{40}$ ]]
    wheel_dir="$diagnostic/wheels/$native"
    (cd "$wheel_dir" && sha256sum --check --status SHA256SUMS)
    (cd "$diagnostic/sites/$native" && sha256sum --check --status "$wheel_dir/binaries.sha256")
    git -C "$source_dir" diff --quiet "$native" HEAD -- bvh r3dg-rasterization gaussian_renderer
    export PYTHONPATH="$diagnostic/sites/$native"
fi
test -z "$(git -C "$source_dir" status --porcelain --untracked-files=normal)"
S2_FORK_COMMIT=$(git -C "$source_dir" rev-parse HEAD)
export S2_FORK_COMMIT
"$python" - "$run_dir/vendor.json" "$S2_FORK_COMMIT" "$pin_key" "$native" "$wheel_dir" <<'PYTHON'
import hashlib
import json
from pathlib import Path
import sys
import sysconfig

with open(sys.argv[1]) as spec:
    manifest = json.load(spec)
    pin = manifest[sys.argv[3]]
    if pin["commit"] != sys.argv[2] or pin.get("native_build_commit", "") != sys.argv[4]:
        raise SystemExit("R3DG checkout differs from the tennis-lab pin")
if sys.argv[3] in {"density_diagnostic", "density_retrain"}:
    training = manifest["density_diagnostic"]
    if training["training_wheel_build_commit"] != manifest["build"]["wheel_build_commit"]:
        raise SystemExit("R3DG density fits require the original training wheel build")
    site = Path(sysconfig.get_path("platlib"))
    for name, digest in training["training_binary_sha256"].items():
        path, = (site / name).glob("_C*.so")
        with path.open("rb") as binary:
            if hashlib.file_digest(binary, "sha256").hexdigest() != digest:
                raise SystemExit(f"Original training binary differs for {name}")
if sys.argv[4]:
    for receipt, key, separator in (
        ("SHA256SUMS", "wheel_sha256", "-"),
        ("binaries.sha256", "binary_sha256", "/"),
    ):
        entries = (line.split() for line in (Path(sys.argv[5]) / receipt).read_text().splitlines())
        hashes = {name.removeprefix("./").split(separator, 1)[0]: digest for digest, name in entries}
        if hashes != pin[key]:
            raise SystemExit(f"R3DG diagnostic build differs from the pinned {receipt}")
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
if [[ "$1" == density-fit || "$1" == density-psnr ]]; then
    shift
    export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
    "$python" -B "$run_dir/run_b00_density_diagnostic.py" "$@"
elif [[ "$1" == capture-psnr ]]; then
    shift
    export PYTHONPATH="$source_dir:$PYTHONPATH"
    /usr/bin/timeout --foreground --signal=TERM --kill-after=5s 4m \
        "$python" -B "$run_dir/evaluate_b00_capture_psnr.py" "$@"
elif [[ "$1" == receiver-sun || "$1" == geometry-comparison ]]; then
    case "$1" in
        receiver-sun) entry=compare_sun_receivers.py ;;
        geometry-comparison) entry=compare_b00_geometries.py ;;
    esac
    shift
    export PYTHONPATH="$source_dir:$PYTHONPATH"
    /usr/bin/timeout --foreground --signal=TERM --kill-after=5s 14m \
        "$python" -B "$run_dir/$entry" "$@"
elif [[ "$1" == b00-smoke ]]; then
    shift
    timeout --foreground --signal=TERM --kill-after=5s 14m bash "$run_dir/b00_smoke.sh" "$python" "$stage" "$@"
elif [[ "$1" == production || "$1" == direct-sun-v2 || "$1" == density-retrain ]]; then
    shift
    timeout --foreground --signal=TERM --kill-after=5s 56m "$python" -m tennis_s2 "$@"
else
    timeout --foreground --signal=TERM --kill-after=5s 14m "$python" -m tennis_s2 "$@"
fi

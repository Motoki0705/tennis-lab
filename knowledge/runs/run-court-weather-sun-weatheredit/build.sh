#!/usr/bin/env bash
set -euo pipefail

# CPU-only build for a detached parent-local-jobs service.
if (( $# != 2 )); then
    echo 'Usage: build.sh VENDOR_ROOT WEATHEREDIT_COMMIT' >&2
    exit 2
fi

vendor_root=$(realpath -e "$1")
commit=$2
checkout="$vendor_root/WeatherEdit"
python="$vendor_root/venv/bin/python"
lock="$vendor_root/requirements.lock"
[[ $(git -C "$checkout" rev-parse HEAD) == "$commit" ]]
[[ -z $(git -C "$checkout" status --porcelain --untracked-files=no -- General_Scene) ]]
[[ -s "$lock" ]]

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export TORCH_CUDA_ARCH_LIST=12.0
export CUDA_VISIBLE_DEVICES=''
export TORCH_EXTENSIONS_DIR="$vendor_root/extension-cache"
export MAX_JOBS=2
export CXX=${CXX:-g++}
unset PYTHONPATH

build_dir=$(mktemp -d "$vendor_root/wheel-build.XXXXXXXX")
printf 'Build directory %s\n' "$build_dir"
uv build --wheel --no-build-isolation --python "$python" --out-dir "$build_dir" \
    "$checkout/General_Scene/submodules/diff-gaussian-rasterization"
wheels=("$build_dir"/*.whl)
[[ ${#wheels[@]} == 1 && -f ${wheels[0]} ]]
uv pip install --python "$python" --no-deps --reinstall "${wheels[0]}"

"$python" - "$vendor_root" "$commit" "$lock" "${wheels[0]}" <<'PY'
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import torch
import torchvision
from diff_gaussian_rasterization import _C

root, commit, lock, wheel = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
cuda_bin = Path(os.environ["CUDA_HOME"]) / "bin"
extension = Path(_C.__file__)
native = subprocess.check_output([str(cuda_bin / "cuobjdump"), "--list-elf", extension], text=True)
if not re.search(r"\bsm_120\b", native) or not hasattr(_C, "rasterize_weather"):
    raise RuntimeError("The W1 rasterizer must contain the weather API and native sm_120 code.")
if (torch.__version__, torch.version.cuda, torchvision.__version__) != (
    "2.9.1+cu130", "13.0", "0.24.1+cu130",
):
    raise RuntimeError("Unexpected torch, CUDA or torchvision build.")

def file_pin(path):
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path.relative_to(root)), "sha256": checksum, "bytes": path.stat().st_size}

result = {
    "schema": "court_weather_sun_weatheredit_build_v1",
    "weatheredit_commit": commit,
    "python": sys.version.split()[0],
    "uv": subprocess.check_output(["uv", "--version"], text=True).strip(),
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "compiler": subprocess.check_output([os.environ["CXX"], "--version"], text=True).splitlines()[0],
    "nvcc": subprocess.check_output([str(cuda_bin / "nvcc"), "--version"], text=True).strip(),
    "cuobjdump_native_elf": native.splitlines(),
    "lock": file_pin(lock),
    "wheel": file_pin(wheel),
    "extension": file_pin(extension),
    "weather_config": file_pin(root / "WeatherEdit/General_Scene/weather_config.json"),
}
payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
temporary = wheel.parent / "build.json"
temporary.write_text(payload)
temporary.replace(root / "build.json")
print(payload, end="")
PY

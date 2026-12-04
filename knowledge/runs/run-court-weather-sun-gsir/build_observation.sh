#!/usr/bin/env bash
set -euo pipefail

vendor=$(realpath -- "$1")
commit=$2
checkout="$vendor/GS-IR-observation"
environment="$vendor/environment"
python="$environment/.venv/bin/python"
build="$vendor/observation-wheels/$commit"
[[ $(git -C "$checkout" rev-parse HEAD) == "$commit" ]]
[[ -z $(git -C "$checkout" status --porcelain --untracked-files=no) ]]
mkdir -p -- "$build"
test ! -e "$build/build-receipt.txt"

export CUDA_VISIBLE_DEVICES=''
export CUDA_HOME=/usr/local/cuda-13.0
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=2
export LIBRARY_PATH="/usr/lib/wsl/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

uv build --wheel --no-build-isolation --python "$python" --out-dir "$build" \
    "$checkout/submodules/diff-gaussian-rasterization"
wheels=("$build"/*.whl)
[[ ${#wheels[@]} == 1 && -f ${wheels[0]} ]]
uv pip install --python "$python" --no-deps --target "$build/site" "${wheels[0]}"
export PYTHONPATH="$build/site"
binary=$("$python" -B - <<'PY'
import torch
from diff_gaussian_rasterization import _C

assert not torch.cuda.is_initialized()
assert "max_render_weights" in _C.rasterize_gaussians.__doc__
print(_C.__file__)
PY
)
[[ "$binary" == "$build/site/"* ]]
"$CUDA_HOME/bin/cuobjdump" -lelf "$binary" > "$build/embedded-kernels.txt"
rg 'sm_120' "$build/embedded-kernels.txt"
(
    printf '%s\n' "$commit"
    sha256sum "$environment/uv.lock" "${wheels[0]}" "$binary"
    g++ --version
    "$CUDA_HOME/bin/nvcc" --version
    "$python" -B -c 'import torch; print(torch.__version__, torch.version.cuda)'
) > "$build/build-receipt.txt"

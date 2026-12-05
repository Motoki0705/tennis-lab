#!/usr/bin/env bash
set -euo pipefail
vendor=$(realpath -e "$1")
diagnostic="$vendor/direct-sun-v2"
source_dir="$diagnostic/source"
python="$vendor/.venv/bin/python"
test "$(findmnt -n -o FSTYPE -T "$diagnostic")" = ext4
test -z "$(git -C "$source_dir" status --porcelain --untracked-files=normal)"
build_commit=$(git -C "$source_dir" rev-parse "${2:-HEAD}")
git -C "$source_dir" diff --quiet "$build_commit" HEAD -- bvh r3dg-rasterization gaussian_renderer
wheel_dir="$diagnostic/wheels/$build_commit"
site="$diagnostic/sites/$build_commit"
mkdir -p "$wheel_dir" "$site"
export CUDA_VISIBLE_DEVICES='' CUDA_HOME=/usr/local/cuda-13.0 TORCH_CUDA_ARCH_LIST=12.0
export TORCH_EXTENSIONS_DIR="$diagnostic/torch-extensions" MAX_JOBS="${MAX_JOBS:-2}"
if ! compgen -G "$wheel_dir/bvh_tracing-*.whl" >/dev/null; then
    uv build "$source_dir/bvh" --wheel --no-build-isolation --python "$python" --out-dir "$wheel_dir"
fi
if ! compgen -G "$wheel_dir/r3dg_rasterization-*.whl" >/dev/null; then
    uv build "$source_dir/r3dg-rasterization" --wheel --no-build-isolation --python "$python" --out-dir "$wheel_dir"
fi
uv pip install --python "$python" --target "$site" --no-deps --reinstall "$wheel_dir"/*.whl
(cd "$wheel_dir" && sha256sum ./*.whl > SHA256SUMS)
export PYTHONPATH="$site"
cd "$source_dir"
"$python" -B - <<'PY' > "$wheel_dir/extensions.txt"
import torch
from bvh_tracing import _C as bvh
from r3dg_rasterization import _C as rasterizer

assert callable(bvh.trace_bvh_first_hit)
assert "max_pixel_weight" in rasterizer.rasterize_gaussians.__doc__
for extension in (bvh, rasterizer):
    print(extension.__file__)
PY
while IFS= read -r extension; do
    "$CUDA_HOME/bin/cuobjdump" -lelf "$extension" > "$wheel_dir/$(basename "$(dirname "$extension")").elf.txt"
    grep -q 'sm_120' "$wheel_dir/$(basename "$(dirname "$extension")").elf.txt"
done < "$wheel_dir/extensions.txt"
(cd "$site" && sha256sum bvh_tracing/_C*.so r3dg_rasterization/_C*.so) > "$wheel_dir/binaries.sha256"
"$python" -B -c 'import platform, torch; print(platform.python_version(), torch.__version__, torch.version.cuda)'
"$CUDA_HOME/bin/nvcc" --version
c++ --version
cat "$wheel_dir/SHA256SUMS"
printf '%s\n' "$build_commit" > "$diagnostic/native-ready.tmp"
mv "$diagnostic/native-ready.tmp" "$diagnostic/native-ready.txt"

#!/usr/bin/env bash
set -euo pipefail
run_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
vendor=$(realpath "$1")
source_dir="$vendor/source"
test "$(findmnt -n -o FSTYPE -T "$vendor")" = ext4
export CUDA_VISIBLE_DEVICES='' CUDA_HOME=/usr/local/cuda-13.0 TORCH_CUDA_ARCH_LIST=12.0
export TORCH_EXTENSIONS_DIR="$vendor/torch-extensions"
export MAX_JOBS="${MAX_JOBS:-2}"
cp "$run_dir/vendor-environment.toml" "$vendor/pyproject.toml"
if [[ -f "$run_dir/uv.lock" ]]; then
    cp "$run_dir/uv.lock" "$vendor/uv.lock"
else
    uv lock --project "$vendor" --python 3.11.15
fi
uv sync --project "$vendor" --locked --no-install-project --inexact --python 3.11.15
py="$vendor/.venv/bin/python"
build_id=$(git -C "$source_dir" rev-parse HEAD)
wheel_dir="$vendor/wheels/$build_id"
mkdir -p "$wheel_dir"
for package in submodules/simple-knn bvh r3dg-rasterization; do
    uv build "$source_dir/$package" --wheel --no-build-isolation --python "$py" --out-dir "$wheel_dir"
done
uv pip install --python "$py" --no-deps --reinstall "$wheel_dir"/*.whl
cd "$source_dir"
"$py" -c 'import platform, torch, torchvision; print(platform.python_version(), torch.__version__, torchvision.__version__, torch.version.cuda)'
c++ --version
"$CUDA_HOME/bin/nvcc" --version
"$py" - <<'PY' > "$wheel_dir/extensions.txt"
import importlib
import torch

for name in ("r3dg_rasterization._C", "simple_knn._C", "bvh_tracing._C"):
    print(importlib.import_module(name).__file__)
PY
while IFS= read -r extension; do
    echo "$extension"
    "$CUDA_HOME/bin/cuobjdump" -lelf "$extension" | tee "$wheel_dir/$(basename "$(dirname "$extension")").elf.txt"
    grep -q 'sm_120' "$wheel_dir/$(basename "$(dirname "$extension")").elf.txt"
done < "$wheel_dir/extensions.txt"
(cd "$wheel_dir" && sha256sum ./*.whl > SHA256SUMS)
sha256sum "$vendor/uv.lock"
"$py" -m tennis_s2 --help

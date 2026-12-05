#!/usr/bin/env bash
set -euo pipefail

mode=$1
vendor=$(realpath -m "$2")
env_dir="$vendor/environment"
python="$env_dir/.venv/bin/python"
mkdir -p "$env_dir"
export CUDA_VISIBLE_DEVICES=''
export CUDA_HOME=/usr/local/cuda-13.0
export TORCH_CUDA_ARCH_LIST=12.0
export TORCH_EXTENSIONS_DIR="$vendor/torch_extensions"
export MAX_JOBS=2
export LIBRARY_PATH="/usr/lib/wsl/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"

if [[ $mode == env ]]; then
    cat > "$env_dir/pyproject.toml" <<'END_TOML'
[project]
name = "tennis-lab-gs-ir-runtime"
version = "0.1.0"
requires-python = ">=3.11,<3.12"
dependencies = [
    "torch==2.9.1+cu130",
    "torchvision==0.24.1+cu130",
    "numpy==1.26.4",
    "scipy==1.15.3",
    "pillow==11.3.0",
    "opencv-python-headless==4.11.0.86",
    "plyfile==1.1.3",
    "kornia==0.7.4",
    "imageio==2.37.0",
    "matplotlib==3.10.3",
    "trimesh==4.7.4",
    "tensorboard==2.21.0",
    "tqdm==4.67.1",
    "setuptools==80.9.0",
    "wheel==0.45.1",
    "ninja==1.11.1.4",
]

[tool.uv]
environments = ["sys_platform == 'linux' and platform_machine == 'x86_64'"]

[tool.uv.sources]
torch = { index = "pytorch-cu130" }
torchvision = { index = "pytorch-cu130" }

[[tool.uv.index]]
name = "pytorch-cu130"
url = "https://download.pytorch.org/whl/cu130"
explicit = true
END_TOML
    uv lock --project "$env_dir" --python 3.11.15
    uv sync --project "$env_dir" --locked --inexact --no-install-project --python 3.11.15
    "$python" -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda)'
    sha256sum "$env_dir/uv.lock"
    exit
fi

if [[ $mode != wheels ]]; then
    printf 'expected env or wheels\n' >&2
    exit 2
fi

gsir="$vendor/GS-IR"
nvd="$vendor/nvdiffrast"
commit=$3
nvd_commit=253ac4fcea7de5f396371124af597e6cc957bfae
[[ $(git -C "$gsir" rev-parse HEAD) == "$commit" && -z $(git -C "$gsir" status --porcelain --untracked-files=no) ]]
[[ $(git -C "$nvd" rev-parse HEAD) == "$nvd_commit" && -z $(git -C "$nvd" status --porcelain --untracked-files=no) ]]
wheel_dir="$vendor/wheels/$commit"
mkdir -p "$wheel_dir"
# Preserve the source checkout for the runtime pin after setuptools generates build metadata.
nvd_build=$(mktemp -d "$wheel_dir/nvdiffrast-build.XXXXXXXX")
git -C "$nvd" archive "$nvd_commit" | tar -xf - -C "$nvd_build"
for package in "$gsir/submodules/simple-knn" "$gsir/submodules/diff-gaussian-rasterization" "$gsir/gs-ir" "$nvd_build" "$gsir/pbr/renderutils"; do
    uv build --wheel --no-build-isolation --python "$python" --out-dir "$wheel_dir" "$package"
done
uv pip install --python "$python" --no-deps --reinstall "$wheel_dir"/*.whl
(
    cd "$gsir"
    export GSIR_REQUIRE_COMPILED_PBR=1
    export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "$python" -c 'import torch, _nvdiffrast_c, renderutils_plugin, tennis_s1.__main__; assert not torch.cuda.is_initialized()'
)
sha256sum "$wheel_dir"/*.whl > "$wheel_dir/SHA256SUMS"
{
    git -C "$gsir" rev-parse HEAD
    git -C "$nvd" rev-parse HEAD
    sha256sum "$env_dir/uv.lock"
    g++ --version
    "$CUDA_HOME/bin/nvcc" --version
    "$python" -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda)'
    extension_root=$("$python" -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
    count=0
    while IFS= read -r -d '' module; do
        printf '\n%s\n' "$module"
        "$CUDA_HOME/bin/cuobjdump" -lelf "$module" | grep 'sm_120' > "$wheel_dir/native-kernels.tmp"
        head -n 1 "$wheel_dir/native-kernels.tmp"
        count=$((count + 1))
    done < <(find "$extension_root" -type f \( -name '_nvdiffrast_c*.so' -o -name 'renderutils_plugin*.so' -o -path '*/simple_knn/_C*.so' -o -path '*/gs_ir/_C*.so' -o -path '*/diff_gaussian_rasterization/_C*.so' \) -print0)
    [[ $count -eq 5 ]]
    rm "$wheel_dir/native-kernels.tmp"
} > "$wheel_dir/build-receipt.txt"

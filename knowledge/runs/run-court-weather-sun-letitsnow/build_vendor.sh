#!/usr/bin/env bash
# Run from the tennis-lab worktree with no GPU allocation.
set -euo pipefail
method=$1
vendor_root=${2:-outputs/court_detection/campaign/weather-sun-ablation-v1/vendor}
run_dir=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
case "$method" in
  letitsnow) rasterizer=diff-gaussian-rasterization ;;
  2dgs) rasterizer=diff-surfel-rasterization ;;
  *) printf 'Unknown method %s\n' "$method" >&2; exit 2 ;;
esac
vendor_dir=$(realpath -e "$vendor_root/$method")
export CUDA_HOME=${W2_BUILD_CUDA_HOME:-/usr/local/cuda-13.0}
export TORCH_CUDA_ARCH_LIST=${W2_BUILD_ARCH:-12.0}
export TORCH_EXTENSIONS_DIR="$vendor_dir/torch-extensions"
export CUDA_VISIBLE_DEVICES=''
export MAX_JOBS=${W2_BUILD_JOBS:-2}
case "$TORCH_CUDA_ARCH_LIST" in
  8.0) native=sm_80 ;;
  12.0) native=sm_120 ;;
  *) printf 'Unsupported W2 build architecture %s\n' "$TORCH_CUDA_ARCH_LIST" >&2; exit 2 ;;
esac
cuobjdump=${W2_BUILD_CUOBJDUMP:-$CUDA_HOME/bin/cuobjdump}

environment="$vendor_dir/venv"
if [[ ! -x "$environment/bin/python" ]]; then
  uv venv --python "${W2_BUILD_PYTHON:-3.11.17}" "$environment"
fi
python="$environment/bin/python"
lock="$run_dir/$method.requirements.lock.txt"
uv pip sync --python "$python" --require-hashes "$lock"

source="$vendor_dir/source"
wheels=$(mktemp -d "$vendor_dir/wheels.XXXXXXXX")
for extension in "$rasterizer" simple-knn; do
  uv build --wheel --no-build-isolation --python "$python" --out-dir "$wheels" \
    "$source/submodules/$extension"
done
uv pip install --python "$python" --no-deps --reinstall "$wheels"/*.whl
(
  git -C "$source" rev-parse HEAD
  git -C "$source" status --short
  git -C "$source" submodule status --recursive
  "${CXX:-c++}" --version
  "$CUDA_HOME/bin/nvcc" --version
  "$python" -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda)'
  sha256sum "$lock" "$wheels"/*.whl
  for wheel in "$wheels"/*.whl; do
    so=$(unzip -Z1 "$wheel" | awk '/\.so$/ {print}')
    unzip -p "$wheel" "$so" > "$wheels/extension.so"
    elf=$("$cuobjdump" --list-elf "$wheels/extension.so")
    printf '%s\n' "$elf"
    [[ "$elf" == *"$native"* ]]
  done
  rm "$wheels/extension.so"
) | tee "$wheels/build.txt"
if [[ "$method" == letitsnow ]]; then
  "$python" -c 'import torch; from diffusers import CogVideoXVideoToVideoPipeline; from transformers import T5EncoderModel; import diffusers, transformers; print(torch.__version__, diffusers.__version__, transformers.__version__)'
  if [[ ${W2_BUILD_CHECK_MPM:-1} == 1 ]]; then
    "$python" -c 'import taichi; print(taichi.__version__)'
  else
    "$python" "$source/optimize.py" --fixed-weather --help > "$wheels/sds-cli.txt"
  fi
fi

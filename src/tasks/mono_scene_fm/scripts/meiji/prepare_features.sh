#!/usr/bin/env bash
# CPU setup, run once per component. Never install into the shared venv.
set -euo pipefail
umask 077
[[ $# == 1 && $1 =~ ^(local|q35|q38|fla|da3|vjepa|vjepab|nvdiffrast)$ ]] || exit 2
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
if [[ $1 == local ]]; then
    cache="${XDG_CACHE_HOME:-$HOME/.cache}/tennis-lab/4891"
    python_bin=.venv/bin/python
    uv=uv
else
    root=${TENNIS_MEIJI_IA_ROOT:?}
    cache="$root/cache"
    python_bin="$root/venv/bin/python"
    uv="$root/opt/bin/uv"
fi
# A failed step leaves nothing half-done behind.
pending=
trap '[[ -z $pending ]] || rm -rf -- "$pending"' EXIT
verify_qwen_weights() {
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
        "$python_bin" -m src.tasks.mono_scene_fm.features.weight_check "$1" \
        --cache "$2" --weight-cache "$cache"
}
if [[ $1 == q35 || $1 == q38 ]]; then
    verify_qwen_weights "$1" "/hpc_share/$USER/eval-3388/cache/hf"
    exit
fi
if [[ $1 == local || $1 == fla ]]; then
    dest="$cache/fla-0.6.2"
    if [[ ! -e "$dest" ]]; then
        pending=$(mktemp -d "$cache/.fla-prep-XXXXXXXX")
        "$uv" pip install --python "$python_bin" --target "$pending" --no-deps --require-hashes \
            --only-binary :all: -r src/tasks/mono_scene_fm/scripts/meiji/fla-requirements.txt
        (cd "$pending" && find . -type f ! -name wheels-installed.sha256 -print0 | sort -z | xargs -0 sha256sum > wheels-installed.sha256)
        mv -Tn "$pending" "$dest"
    fi
    (cd "$dest" && sha256sum --quiet -c wheels-installed.sha256)
    if [[ $1 == local ]]; then
        hf="${QWEN35_CACHE:-$HOME/.cache/huggingface/hub}"
        "$python_bin" - "$hf" <<'PY'
import sys
from huggingface_hub import snapshot_download
from src.tasks.mono_scene_fm.features.backbones import backbone

spec = backbone("q35").spec
snapshot_download(
    repo_id=spec.backbone, revision=spec.revision, cache_dir=sys.argv[1],
    allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt"],
)
PY
        verify_qwen_weights q35 "$hf"
    fi
    exit
fi
if [[ $1 == vjepab ]]; then
    # The code is that of vjepa. The weights are 1.7 GB, and go where every job on all
    # matches looks for the encoders, whatever work root prepares them.
    cache="/hpc_share/$USER/qwen4-4891/cache"
    [[ -d "$cache/encoder-code/vjepa" ]]
    name=vjepa2_1_vitb_dist_vitG_384.pt
    digest=$("$python_bin" -c 'from src.tasks.mono_scene_fm.features.backbones import ENCODERS; print(ENCODERS["vjepab"][1])')
    mkdir -p "$cache/encoders"
    if [[ ! -e "$cache/encoders/$name" ]]; then
        pending=$(mktemp -d "$cache/encoders/.prep-XXXXXXXX")
        curl -fsS --retry 5 --speed-limit 100000 --speed-time 30 -o "$pending/$name" \
            "https://dl.fbaipublicfiles.com/vjepa2/$name"
        echo "$digest  $pending/$name" | sha256sum --quiet -c -
        mv -Tn "$pending/$name" "$cache/encoders/$name"
    fi
    echo "$digest  $cache/encoders/$name" | sha256sum --quiet -c -
    exit
fi
if [[ $1 == nvdiffrast ]]; then
    # NVIDIA Source Code License (1-Way Commercial): research or evaluation only. Built
    # for the A100 with the nvcc and GCC of this work root, outside of its venv.
    : "${CUDA_HOME:?}" "${CXX:?}"
    [[ ${TORCH_CUDA_ARCH_LIST:-} == 8.0 ]]
    revision=253ac4fcea7de5f396371124af597e6cc957bfae
    dest="$cache/nvdiffrast-0.4.0"
    if [[ ! -e "$dest" ]]; then
        # The toolkit here is nvcc and cudart alone. As in bootstrap.sh, the headers that
        # PyTorch includes from the math libraries are those of the locked NVIDIA wheels.
        headers=$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cu13/include
        for header in cublas_v2.h cusolverDn.h cusparse.h; do
            [[ -f "$headers/$header" ]] || { echo "Missing $headers/$header" >&2; exit 1; }
        done
        pending=$(mktemp -d "$cache/.nvdiffrast-XXXXXXXX")
        git -C "$pending" init -q source
        git -C "$pending/source" fetch --depth 1 https://github.com/NVlabs/nvdiffrast.git "$revision"
        git -C "$pending/source" checkout -q --detach "$revision"
        CPATH="$headers" "$uv" pip install --python "$python_bin" --target "$pending/installed" --no-deps \
            --no-build-isolation "$pending/source"
        cp "$pending/source/LICENSE.txt" "$pending/installed/nvdiffrast/LICENSE.txt"
        (cd "$pending/installed" && find . -type f ! -name installed.sha256 -print0 | sort -z | xargs -0 sha256sum > installed.sha256)
        mv -Tn "$pending/installed" "$dest"
    fi
    (cd "$dest" && sha256sum --quiet -c installed.sha256)
    PYTHONPATH="$dest" "$python_bin" -c 'import nvdiffrast, nvdiffrast.torch; assert nvdiffrast.__version__ == "0.4.0"'
    exit
fi
mkdir -p "$cache/encoder-code"
case $1 in
    vjepa) repo=facebookresearch/vjepa2 ;;
    da3) repo=ByteDance-Seed/Depth-Anything-3 ;;
esac
revision=$("$python_bin" -c 'import sys; from src.tasks.mono_scene_fm.features.backbones import ENCODERS; print(ENCODERS[sys.argv[1]][0])' "$1")
dest="$cache/encoder-code/$1"
if [[ ! -e "$dest" ]]; then
    pending=$(mktemp -d "$cache/encoder-code/.prep-XXXXXXXX")
    git -C "$pending" init -q
    git -C "$pending" fetch --depth 1 "https://github.com/$repo.git" "$revision"
    git -C "$pending" checkout -q --detach "$revision"
    mv -Tn "$pending" "$dest"
fi
[[ $(git -C "$dest" rev-parse HEAD) == "$revision" && -z $(git -C "$dest" status --porcelain) ]]

#!/usr/bin/env bash
# CPU setup, run once per component. Never install into the shared venv.
set -euo pipefail
umask 077
[[ $# == 1 && $1 =~ ^(local|fla|da3|vjepa)$ ]] || exit 2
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
mkdir -p "$cache/encoder-code"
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
        "$python_bin" - "${QWEN35_CACHE:-$HOME/.cache/huggingface/hub}" <<'PY'
import sys
from huggingface_hub import snapshot_download
from src.tasks.mono_scene_fm.features.backbones import backbone

spec = backbone("q35").spec
snapshot_download(
    repo_id=spec.backbone, revision=spec.revision, cache_dir=sys.argv[1],
    allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt"],
)
PY
    fi
    exit
fi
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

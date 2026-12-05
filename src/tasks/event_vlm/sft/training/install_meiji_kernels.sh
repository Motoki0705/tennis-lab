#!/usr/bin/env bash
# Build the pinned CUDA extensions on a meiji-ia CPU job.
set -euo pipefail
umask 077
: "${LSB_JOBID:?Run in an LSF CPU job}"
: "${TENNIS_MEIJI_IA_ROOT:?Set the private meiji-ia root}"
root="$TENNIS_MEIJI_IA_ROOT"
requirements=$(cd -- "$(dirname -- "$0")" && pwd)
remote="$root/checkout/.agents/skills/tennis-meiji-ia/scripts/remote"
export CUDA_VISIBLE_DEVICES='' USE_HUB_KERNELS=0
export CAUSAL_CONV1D_FORCE_BUILD=TRUE FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS=80
export MAX_JOBS="${LSB_DJOB_NUMPROC:-1}" NVCC_THREADS=1
source "$remote/env.sh" --job
export CPATH="$root/venv/lib/python3.11/site-packages/nvidia/cu13/include${CPATH:+:$CPATH}"
stage=$(mktemp -d "$root/preparation/kernel-build.XXXXXXXX")
case "${1:-all}" in
    all) backends=(linear-kernel flash-attn) ;;
    linear-kernel|flash-attn) backends=("$1") ;;
    *) echo 'usage: install_meiji_kernels.sh [all|linear-kernel|flash-attn]' >&2; exit 2 ;;
esac

uv pip install --python "$root/venv/bin/python" --target "$stage/build" \
    --no-deps --require-hashes -r "$remote/build-constraints.txt"
export PYTHONPATH="$stage/build:$PYTHONPATH"
for backend in "${backends[@]}"; do
    destination="$root/$backend"
    if [[ -e "$destination" ]]; then
        printf 'Kernel overlay already exists at %s\n' "$backend" >&2
        exit 1
    fi
    if [[ "$backend" == flash-attn ]]; then
        read -r package separator url digest < "$requirements/flash-attn-requirements.txt"
        [[ "$package" == flash-attn && "$separator" == @ && "$digest" =~ ^--hash=sha256:[0-9a-f]{64}$ ]]
        archive="$stage/flash-attn.tar.gz"
        curl -q --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
            --connect-timeout 15 --max-time 300 --output "$archive" "$url"
        printf '%s  %s\n' "${digest#--hash=sha256:}" "$archive" | sha256sum --check --status
        python - "$archive" "$stage" <<'PY'
import sys
import tarfile
from pathlib import Path

archive, stage = map(Path, sys.argv[1:])
with tarfile.open(archive, "r:gz") as bundle:
    bundle.extractall(stage, filter="data")
setup = stage / "flash_attn-2.8.3.post2/setup.py"
source = setup.read_text(encoding="utf-8")
if source.count('"-std=c++17"') != 4:
    raise ValueError("Unexpected FlashAttention compiler flags")
# Torch 2.15 requires C++20 in both CUDA-package compiler flag lists.
setup.write_text(source.replace('"-std=c++17"', '"-std=c++20"', 2), encoding="utf-8")
PY
        arguments=("$stage/flash_attn-2.8.3.post2")
    else
        arguments=(--require-hashes -r "$requirements/$backend-requirements.txt")
    fi
    uv pip install --python "$root/venv/bin/python" --target "$stage/$backend" \
        --no-build-isolation --no-deps "${arguments[@]}"
    mv -T -- "$stage/$backend" "$destination"
    (cd "$root" && sha256sum "$backend/"*cuda*.so)
done

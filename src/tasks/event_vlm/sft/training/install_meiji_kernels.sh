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

uv pip install --python "$root/venv/bin/python" --target "$stage/build" \
    --no-deps --require-hashes -r "$remote/build-constraints.txt"
export PYTHONPATH="$stage/build:$PYTHONPATH"
for backend in linear-kernel flash-attn; do
    destination="$root/$backend"
    if [[ -e "$destination" ]]; then
        printf 'Kernel overlay already exists at %s\n' "$backend" >&2
        exit 1
    fi
    uv pip install --python "$root/venv/bin/python" --target "$stage/$backend" \
        --no-build-isolation --no-deps --require-hashes -r "$requirements/$backend-requirements.txt"
    mv -T -- "$stage/$backend" "$destination"
done

cd "$root"
sha256sum linear-kernel/causal_conv1d_cuda*.so flash-attn/flash_attn_2_cuda*.so

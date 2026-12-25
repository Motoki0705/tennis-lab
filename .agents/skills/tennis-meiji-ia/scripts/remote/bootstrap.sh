#!/usr/bin/env bash
# CPU-only installation. Also accepts stdin: bash -s -- <full commit> < bootstrap.sh
set -euo pipefail
umask 077

fail() { printf 'bootstrap: %s\n' "$*" >&2; exit 1; }
stage_log() { printf '[bootstrap] t=%ss %s\n' "$SECONDS" "$*"; }

[[ $# -eq 1 && "$1" =~ ^[0-9a-f]{40}$ ]] || fail "usage: bash bootstrap.sh <full commit SHA>"
commit=$1
root="${TENNIS_MEIJI_IA_ROOT:-/hpc_share/$(id -un)}"
repo_url="${TENNIS_MEIJI_IA_REPO_URL:-https://github.com/Motoki0705/tennis-lab.git}"
checkout="$root/checkout"
downloads="$root/cache/downloads"
job_manifest="$root/cache/job-artifacts.sha256"
environment_commit="$root/cache/environment-commit"
environment_inputs="$root/cache/environment-inputs"

# Guard managed paths before creating files or invoking installers.
[[ "$root" == /* && "$root" != / && "$(realpath -m -- "$root")" == "$root" ]] ||
    fail "root must be an absolute, resolved directory"
for path in .bootstrap.lock checkout checkout/.git checkout/third_party checkout/third_party/DINO \
    checkout/third_party/dinov3 checkout/outputs checkout/outputs/dino_extension \
    venv data runs cache cache/{tmp,downloads,config,share,state,uv,huggingface,torch,torch_extensions,triton,cuda,matplotlib,extension-path,environment-commit,environment-inputs,job-artifacts.sha256} \
    opt opt/{bin,bin/uv,bin/ninja,cuda,python,system,system/bin,uv-tools}; do
    [[ ! -L "$root/$path" ]] || fail "managed path is a symlink: $path"
done
mkdir -p -- "$downloads" "$root"/{cache/tmp,opt/bin,data,runs}
exec {lock_fd}>> "$root/.bootstrap.lock"
flock -n "$lock_fd" || fail "another bootstrap already holds this root"
if [[ -e "$environment_commit" ]]; then
    [[ -f "$environment_commit" && "$(< "$environment_commit")" == "$commit" ]] ||
        fail "root was bootstrapped for a different commit; use a separate root for $commit"
fi
stage="$(mktemp -d "$root/cache/tmp/bootstrap.XXXXXXXX")"
trap 'rm -rf -- "$stage"' EXIT

export GIT_CONFIG_GLOBAL=/dev/null GIT_TERMINAL_PROMPT=0
export XDG_CONFIG_HOME="$root/cache/config" TMPDIR="$root/cache/tmp"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
unset GIT_DIR GIT_WORK_TREE GIT_COMMON_DIR GIT_INDEX_FILE GITHUB_PATH PYTHONHOME PYTHONPATH VIRTUAL_ENV

stage_log "checkout $commit"
if [[ ! -e "$checkout" ]]; then
    git init -q "$stage/checkout"
    git -C "$stage/checkout" remote add origin "$repo_url"
    git -C "$stage/checkout" fetch -q --depth 1 origin "$commit"
    git -C "$stage/checkout" checkout -q --detach "$commit"
    mv -T -- "$stage/checkout" "$checkout"
fi
[[ -d "$checkout/.git" && "$(git -C "$checkout" rev-parse --show-toplevel)" == "$checkout" ]] ||
    fail "checkout is not a standalone git checkout"
[[ "$(git -C "$checkout" rev-parse HEAD)" == "$commit" ]] ||
    fail "checkout is at a different commit; use a separate root for $commit"
[[ "$(git -C "$checkout" remote get-url origin)" == "$repo_url" ]] ||
    fail "checkout origin differs from the requested repository"
venv_link="$checkout/.venv"
if [[ -e "$venv_link" || -L "$venv_link" ]]; then
    [[ -L "$venv_link" && "$(readlink "$venv_link")" == ../venv ]] ||
        fail "checkout/.venv must link to ../venv"
fi
# The repository's /.venv/ ignore rule covers directories. Git reports our symlink.
checkout_status="$(git --no-optional-locks -C "$checkout" status --porcelain --ignore-submodules=none)"
[[ -z "$checkout_status" || ( "$checkout_status" == '?? .venv' && -L "$venv_link" ) ]] ||
    fail "checkout has local changes"

export TENNIS_MEIJI_IA_ROOT="$root"
remote_scripts="$checkout/.agents/skills/tennis-meiji-ia/scripts/remote"
[[ -f "$remote_scripts/environment_inputs.py" ]] || fail "use a commit that includes the environment input contract"
entry=${BASH_SOURCE[0]:-}
if [[ -z "$entry" || "$(realpath -m -- "$entry")" != "$remote_scripts/bootstrap.sh" ]]; then
    # stdin and other launchers only obtain the checkout. Run its pinned builder.
    flock -u "$lock_fd"
    bash "$remote_scripts/bootstrap.sh" "$commit"
    exit
fi
source "$remote_scripts/env.sh" --bootstrap
[[ -x "$CC" && -x "$CXX" ]] || fail "RHEL 8 GCC Toolset 11 is required"
if [[ -e "$job_manifest" ]]; then
    [[ -f "$job_manifest" ]] || fail "job artifact manifest is not a regular file"
    mv -T -- "$job_manifest" "$stage/previous-job-artifacts.sha256"
fi

fetch() {
    local url=$1 digest=$2 archive="$downloads/${3:-${1##*/}}"
    [[ ! -L "$archive" ]] || fail "download cache entry is a symlink: ${archive##*/}"
    if [[ ! -f "$archive" ]]; then
        curl -q --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
            --connect-timeout 15 --max-time 300 --output "$stage/download" "$url" ||
            fail "download failed: ${archive##*/}"
        printf "%s  %s\n" "$digest" "$stage/download" | sha256sum -c --status ||
            fail "SHA-256 mismatch: ${archive##*/}"
        mv -T -- "$stage/download" "$archive" || fail "could not publish cache entry: ${archive##*/}"
    else
        printf "%s  %s\n" "$digest" "$archive" | sha256sum -c --status ||
            fail "SHA-256 mismatch: ${archive##*/}"
    fi
    printf "%s\n" "$archive"
}

uv="$root/opt/bin/uv"
uv_version=0.13.10
if [[ ! -x "$uv" || "$("$uv" --version)" != "uv $uv_version "* ]]; then
    uv_archive=$(fetch "https://github.com/astral-sh/uv/releases/download/$uv_version/uv-x86_64-unknown-linux-gnu.tar.gz" \
        bf65ac1a0af10f92c522d91ac096c7c0a39657647b155577e7836c2cbbb4526c \
        "uv-$uv_version-x86_64-unknown-linux-gnu.tar.gz") || exit 1
    tar -zxOf "$uv_archive" uv-x86_64-unknown-linux-gnu/uv > "$stage/uv"
    chmod 0755 "$stage/uv"
    mv -T -- "$stage/uv" "$uv"
fi
[[ "$("$uv" --version)" == "uv $uv_version "* ]] || fail "unexpected uv version"

cd "$checkout"
python_version=3.11.15
project_python="$(cat .python-version)"
[[ "$python_version" == "$project_python" || "$python_version" == "$project_python".* ]] ||
    fail "Python $python_version does not satisfy .python-version ($project_python)"
stage_log "sync locked GPU environment (Python $python_version)"
uv_args=(--no-config --no-progress)
build_args=(--preview-features build-dependency-hashes --require-build-hashes
    --build-constraints "$remote_scripts/build-constraints.txt")
python="$root/venv/bin/python"
"$uv" "${uv_args[@]}" python install --no-bin "$python_version"
"$uv" "${uv_args[@]}" venv --allow-existing --managed-python --python "$python_version" "$root/venv"
# --no-config also skips [tool.uv] of the project. Repeat the resolver setting that
# uv.lock records, or --locked reports that the lockfile is outdated.
"$uv" "${uv_args[@]}" export --locked --prerelease disallow --no-emit-project --format pylock.toml \
    --no-default-groups --group dev --group gpu --extra rfdetr --extra tensorrt \
    --output-file "$stage/pylock.toml" --quiet
# torchreid is an sdist in the GPU lock. Discard wheels from prior unconstrained builds.
"$uv" "${uv_args[@]}" cache clean torchreid
"$uv" "${uv_args[@]}" pip sync --preview-features pylock "${build_args[@]}" \
    --python "$python" --require-hashes --reinstall-package torchreid "$stage/pylock.toml"
"$uv" "${uv_args[@]}" pip install --no-cache "${build_args[@]}" \
    --python "$python" --no-deps --editable .
if [[ ! -L "$venv_link" ]]; then
    ln -s ../venv "$venv_link"
fi

stage_log "prepare CUDA 13.2, GCC Toolset 11, Ninja and system binaries"
if [[ ! -d "$root/opt/cuda" ]]; then
    mkdir -- "$stage/cuda"
    # Checksums from NVIDIA CUDA RHEL 8 x86_64 repository primary metadata.
    while read -r digest rpm; do
        archive=$(fetch "https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/$rpm" "$digest") || exit 1
        (cd "$stage/cuda" && rpm2cpio "$archive" | cpio -idmu --quiet --no-absolute-filenames)
    done <<'CUDA_RPMS'
c9b52eb259023c524f91ebd91874fae639701561973871e5b576b50662aa034c cuda-compat-13-2-595.112.13-1.el8.x86_64.rpm
87ab9c4da98f381671f228d8da44a2a776d05cc67e8494ce594cb3b8ae5218c4 cuda-nvcc-13-2-13.2.86-1.x86_64.rpm
6450c6ea411c070b34922aafb4a562150e2a91f94eb6a8c55b5417dc86eaf93d cuda-crt-13-2-13.2.86-1.x86_64.rpm
1d43dd4fbb55ad766d0ea54ca41a153bafd1b8ffac54e2adada248d5b71c76b1 libnvvm-13-2-13.2.86-1.x86_64.rpm
3181bb1d5bb0e53738d5cdd832523a309412a4b2c5eb6cf81bc7ed3f7df242cd cuda-cudart-13-2-13.2.86-1.x86_64.rpm
d9f53afe18d5910b3c356944d74a077a95ebe1a565fca9c7864a57122f751d20 cuda-cudart-devel-13-2-13.2.86-1.x86_64.rpm
d65a7eacd3d8550aabb94bd45f8c22830c8b5f34183a95ab896911f0c0be29eb cuda-cccl-13-2-13.2.86-1.x86_64.rpm
f7642357709e4cfa58aceb872526e89f3506b4ed922feecc48cfa768e959cd6f cuda-culibos-devel-13-2-13.2.86-1.x86_64.rpm
7ed69c5032d7202c689074b37f08e3cee73a37d15c64fb3d0995dabb6f87c4da cuda-driver-devel-13-2-13.2.86-1.x86_64.rpm
CUDA_RPMS
    mv -T -- "$stage/cuda" "$root/opt/cuda"
fi
[[ -r "$CUDA_HOME/compat/libcuda.so.1" && -x "$CUDA_HOME/bin/nvcc" ]] ||
    fail "CUDA toolkit or compatibility libraries are missing in opt/cuda"
if [[ ! -x "$root/opt/bin/ninja" ]]; then
    ninja_archive=$(fetch https://github.com/ninja-build/ninja/releases/download/v1.13.2/ninja-linux.zip \
        5749cbc4e668273514150a80e387a957f933c6ed3f5f11e03fb30955e2bbead6) || exit 1
    unzip -p "$ninja_archive" ninja > "$stage/ninja"
    chmod 0755 "$stage/ninja"
    mv -T -- "$stage/ninja" "$root/opt/bin/ninja"
fi
[[ "$("$root/opt/bin/ninja" --version)" == 1.13.2 ]] || fail "unexpected Ninja version"
# Publish fresh binaries from the verified archives before recording their hashes.
"$python" -m scripts.ci_metrics.system_deps --cache "$downloads" --output "$root/opt/system"

stage_log "prepare scene submodules and the DINO CUDA extension"
git submodule update --init --depth 1 -- third_party/DINO third_party/dinov3
export MEIJI_IA_BUILD_LOG="$(mktemp -d "$root/runs/bootstrap.XXXXXXXX")"
"$python" - <<'PY'
import os
import sysconfig
from pathlib import Path

import torch
from src.tennis_scene.installation import ensure_dino_build
from src.utils.checkout_setup import SetupLog, TorchBuild, write_text_atomic
from src.utils.cuda_setup import select_toolkit

build = TorchBuild(str(torch.__version__), torch.version.cuda)
if build.cuda != "13.2":
    raise RuntimeError(f"Expected CUDA 13.2 from uv.lock, got {build}")
# CUDAContextLight.h needs the math headers shipped by the locked NVIDIA wheels.
math_headers = Path(sysconfig.get_path("purelib")) / "nvidia/cu13/include"
for header in ("cublas_v2.h", "cusolverDn.h", "cusparse.h"):
    if not (math_headers / header).is_file():
        raise RuntimeError(f"Missing CUDA wheel header: {math_headers / header}")
os.environ["CPATH"] = str(math_headers)
toolkit = select_toolkit(build.cuda)
print(f"[toolkit] {toolkit.detail}; torch={build.version}", flush=True)
checkout = Path.cwd()
log = SetupLog(checkout, Path(os.environ["MEIJI_IA_BUILD_LOG"]))
extension = ensure_dino_build(log, build, toolkit)
write_text_atomic(checkout.parent / "cache/extension-path", f"{extension}\n")
PY
stage_log "record job artifact checksums"
source "$remote_scripts/env.sh" --record > "$stage/job-artifacts.sha256"
python3 -Es "$remote_scripts/environment_inputs.py" "$checkout" "$commit" > "$stage/environment-inputs"
[[ -s "$stage/environment-inputs" ]] || fail "could not record the environment input tree"
printf '%s\n' "$commit" > "$stage/environment-commit"
mv -T -- "$stage/environment-commit" "$environment_commit"
mv -T -- "$stage/environment-inputs" "$environment_inputs"
mv -T -- "$stage/job-artifacts.sha256" "$job_manifest"
stage_log "environment ready for $commit"

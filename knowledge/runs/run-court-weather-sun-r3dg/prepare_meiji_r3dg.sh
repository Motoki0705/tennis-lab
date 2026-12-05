#!/usr/bin/env bash
# Run this on the LSF CPU queue with the established meiji-ia runtime.
set -euo pipefail
umask 077
run_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
runtime=$(realpath -e "$1")
vendor=$(realpath "$2")
mkdir -p "$vendor/cache/tmp" "$vendor/inspection"
exec 9>"$vendor/.build.lock"
flock -n 9
export TENNIS_MEIJI_IA_ROOT="$runtime"
source "$runtime/checkout/.agents/skills/tennis-meiji-ia/scripts/remote/env.sh" --job
unset UV_PROJECT_ENVIRONMENT PYTHONPATH
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export UV_CACHE_DIR="$vendor/cache/uv" TMPDIR="$vendor/cache/tmp"
export R3DG_BUILD_CUDA_HOME="$CUDA_HOME" R3DG_BUILD_PYTHON="$runtime/venv/bin/python"
export R3DG_BUILD_ARCH=8.0 MAX_JOBS="${MAX_JOBS:-1}"

rpm=cuda-cuobjdump-13-2-13.2.86-1.x86_64.rpm
rpm_sha=0485173891c1ea2f42fc4be5aa0272981c57aba5e5c21408bfd0be189d1f4247
inspection="$vendor/inspection"
if [[ ! -f "$inspection/$rpm" ]]; then
    curl -q --fail --silent --show-error --location --proto '=https' --max-time 60 \
        "https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/$rpm" \
        -o "$inspection/$rpm.partial"
    printf '%s  %s\n' "$rpm_sha" "$inspection/$rpm.partial" | sha256sum --check
    mv "$inspection/$rpm.partial" "$inspection/$rpm"
fi
printf '%s  %s\n' "$rpm_sha" "$inspection/$rpm" | sha256sum --check
(cd "$inspection" && rpm2cpio "$rpm" | cpio -idmu --quiet --no-absolute-filenames)
export R3DG_BUILD_CUOBJDUMP="$inspection/usr/local/cuda-13.2/bin/cuobjdump"
test -x "$R3DG_BUILD_CUOBJDUMP"

read -r fork_url fork_commit < <("$R3DG_BUILD_PYTHON" -B - "$run_dir/vendor.json" <<'PYTHON'
import json
import sys

with open(sys.argv[1]) as spec:
    pin = json.load(spec)["direct_sun_v2"]
print(pin["url"], pin["commit"])
PYTHON
)
source_dir="$vendor/source"
if [[ ! -d "$source_dir/.git" ]]; then
    git init "$source_dir"
    git -C "$source_dir" remote add origin "$fork_url"
fi
[[ $(git -C "$source_dir" remote get-url origin) == "$fork_url" ]]
if ! git -C "$source_dir" cat-file -e "$fork_commit^{commit}"; then
    git -C "$source_dir" fetch --depth 1 origin "$fork_commit"
fi
git -C "$source_dir" switch --detach "$fork_commit"
[[ $(git -C "$source_dir" rev-parse HEAD) == "$fork_commit" ]]
test -z "$(git -C "$source_dir" status --porcelain --untracked-files=normal)"
bash "$run_dir/build_vendor.sh" "$vendor"
{
    printf 'tennis-lab bootstrap commit %s\n' "$(< "$runtime/cache/environment-commit")"
    printf 'R3DG fork commit %s\n' "$fork_commit"
    "$vendor/.venv/bin/python" -B -c 'import platform, torch, torchvision; print(platform.python_version(), torch.__version__, torchvision.__version__, torch.version.cuda)'
    "$CUDA_HOME/bin/nvcc" --version
    c++ --version
    cat "$vendor/wheels/$fork_commit/SHA256SUMS"
    sha256sum "$vendor/uv.lock"
} > "$vendor/environment-ready.tmp"
mv "$vendor/environment-ready.tmp" "$vendor/environment-ready.txt"

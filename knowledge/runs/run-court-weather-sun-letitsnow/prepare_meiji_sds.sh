#!/usr/bin/env bash
# Prepare the isolated W2 runtime in an LSF CPU job.
set -euo pipefail
runtime=$(realpath -e "$1")
work=$(realpath -e "$2")
run_dir=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
umask 077
exec 9>"$work/.environment.lock"
flock -n 9
export TENNIS_MEIJI_IA_ROOT="$runtime"
source "$runtime/checkout/.agents/skills/tennis-meiji-ia/scripts/remote/env.sh" --job
unset UV_PROJECT_ENVIRONMENT PYTHONPATH HF_HUB_OFFLINE
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export UV_CACHE_DIR="$work/cache/uv" HF_HOME="$work/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" TMPDIR="$work/tmp"
export W2_BUILD_CUDA_HOME="$CUDA_HOME" W2_BUILD_ARCH=8.0 W2_BUILD_JOBS=1
export W2_BUILD_PYTHON="$runtime/venv/bin/python"
export W2_BUILD_CHECK_MPM=0
mkdir -p "$work/vendor/letitsnow" "$TMPDIR"

rpm=cuda-cuobjdump-13-2-13.2.86-1.x86_64.rpm
rpm_sha=0485173891c1ea2f42fc4be5aa0272981c57aba5e5c21408bfd0be189d1f4247
tool_dir="$work/inspect-cuda"
mkdir -p "$tool_dir"
if [[ ! -f "$tool_dir/$rpm" ]]; then
  curl -q --fail --silent --show-error --location --proto '=https' --max-time 60 \
    "https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/$rpm" \
    -o "$tool_dir/$rpm.partial"
  printf '%s  %s\n' "$rpm_sha" "$tool_dir/$rpm.partial" | sha256sum --check
  mv "$tool_dir/$rpm.partial" "$tool_dir/$rpm"
fi
printf '%s  %s\n' "$rpm_sha" "$tool_dir/$rpm" | sha256sum --check
(cd "$tool_dir" && rpm2cpio "$rpm" | cpio -idmu --quiet --no-absolute-filenames)
export W2_BUILD_CUOBJDUMP="$tool_dir/usr/local/cuda-13.2/bin/cuobjdump"
test -x "$W2_BUILD_CUOBJDUMP"

read -r fork_url fork_commit < <("$runtime/venv/bin/python" - "$run_dir/vendor.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    vendor = json.load(stream)["repositories"][0]
print(vendor["fork_url"], vendor["commit"])
PY
)
source_dir="$work/vendor/letitsnow/source"
if [[ ! -d "$source_dir/.git" ]]; then
  git init "$source_dir"
  git -C "$source_dir" remote add origin "$fork_url"
fi
[[ $(git -C "$source_dir" remote get-url origin) == "$fork_url" ]]
if ! git -C "$source_dir" cat-file -e "$fork_commit^{commit}"; then
  git -C "$source_dir" fetch --depth 1 origin "$fork_commit"
fi
git -C "$source_dir" checkout --detach "$fork_commit"
[[ $(git -C "$source_dir" rev-parse HEAD) == "$fork_commit" ]]
bash "$run_dir/build_vendor.sh" letitsnow "$work/vendor"

python="$work/vendor/letitsnow/venv/bin/python"
snapshot=$(PYTHONPATH="$source_dir" "$python" - <<'PY'
from huggingface_hub import snapshot_download
from weather_io import MODEL_ID, MODEL_REVISION

print(snapshot_download(
    MODEL_ID,
    revision=MODEL_REVISION,
    allow_patterns=["model_index.json", "scheduler/*", "transformer/*.json",
                    "transformer/*.safetensors", "vae/*.json", "vae/*.safetensors"],
))
PY
)
(cd "$snapshot" && sha256sum --check "$run_dir/sds-model.sha256.txt")
{
  printf 'tennis-lab bootstrap commit %s\n' "$(cat "$runtime/cache/environment-commit")"
  printf 'Let it Snow! commit %s\n' "$fork_commit"
  "$python" --version
  "$python" -c 'import torch, diffusers; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), diffusers.__version__)'
  "$W2_BUILD_CUOBJDUMP" --version
  sha256sum "$run_dir/letitsnow.requirements.lock.txt" "$run_dir/sds-model.sha256.txt"
} > "$work/environment-ready.txt.partial"
mv "$work/environment-ready.txt.partial" "$work/environment-ready.txt"

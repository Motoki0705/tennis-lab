#!/usr/bin/env bash
# Create a dedicated environment that reads the pinned checkout's Torch stack.
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Usage: %s <new run-owned environment directory>\n' "$0" >&2
    exit 2
fi

run_dir=$(cd -- "$(dirname -- "$0")" && pwd)
checkout=$(git -C "$run_dir" rev-parse --show-toplevel)
main_checkout=$(dirname -- "$(git -C "$run_dir" rev-parse --path-format=absolute --git-common-dir)")
output_root=$(realpath -m -- "$main_checkout/.worktree-outputs")
destination=$(realpath -m -- "$1")
shared_env=$(realpath -- "$checkout/.venv")

if [[ "$destination" != "$output_root/"* ]] &&
   [[ "$destination" == "$main_checkout" || "$destination" == "$main_checkout/"* ]]; then
    printf 'Use a directory outside the repository or under .worktree-outputs.\n' >&2
    exit 2
fi
if [[ -e "$destination" || "$destination" == "$shared_env/"* ]]; then
    printf 'Use a new directory separate from the shared environment.\n' >&2
    exit 2
fi

shared_site=$("$shared_env/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
uv venv --python "$shared_env/bin/python" "$destination"
uv pip install --python "$destination/bin/python" --no-deps 'bytecode==0.16.2'
"$destination/bin/python" - "$shared_site" <<'PY'
import sys
import sysconfig
from pathlib import Path

site_packages = Path(sysconfig.get_path("purelib"))
(site_packages / "tennis_lab_shared_dependencies.pth").write_text(sys.argv[1] + "\n")
PY

CUDA_VISIBLE_DEVICES='' "$destination/bin/python" -c \
    'import bytecode, cv2, numpy, scipy, torch, torchvision, yaml; print(torch.__version__, torchvision.__version__, cv2.__version__)'

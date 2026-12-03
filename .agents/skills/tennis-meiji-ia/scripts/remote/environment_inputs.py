"""Git objects that identify the meiji-ia environment (host Python 3.6)."""

import subprocess
import sys

REMOTE = ".agents/skills/tennis-meiji-ia/scripts/remote/"
INPUTS = (
    ".gitmodules",
    ".python-version",
    "pyproject.toml",
    "setup.py",
    "uv.lock",
    REMOTE + "bootstrap.sh",
    REMOTE + "build-constraints.txt",
    REMOTE + "env.sh",
    REMOTE + "environment_inputs.py",
    "scripts/build_dino_extension.sh",
    "scripts/ci_metrics/system-deps.json",
    "scripts/ci_metrics/system_deps.py",
    "src/tennis_scene/installation.py",
    "src/utils/checkout_setup.py",
    "src/utils/configuration/operations.py",
    "src/utils/cuda_setup.py",
    "src/utils/models/components/ops",
    "third_party/DINO",
    "third_party/dinov3",
)


def input_tree(repo, commit):
    # Include modes, blob IDs, directory tree IDs, and gitlinks in Git's own order.
    return subprocess.check_output(
        ["git", "-C", str(repo), "ls-tree", "--full-tree", commit, "--", *INPUTS],
        stderr=subprocess.PIPE, timeout=15,
    )


if __name__ == "__main__":
    sys.stdout.buffer.write(input_tree(*sys.argv[1:]))

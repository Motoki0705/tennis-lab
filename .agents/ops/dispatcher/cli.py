"""Lock the source checkout before loading the CLI implementation."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(sys.argv[0]).resolve().parents[1]))
from lib.checkout_lock import run_cli  # noqa: E402

if __name__ == "__main__":
    run_cli(
        "dispatcher.cli_impl",
        root_options=("--state-dir", "--parent-state-dir"),
        finite_commands=("run",),
        maintenance_commands=("status",),
    )

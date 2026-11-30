"""Lock the source checkout before loading the CLI implementation."""

import time

# The metrics timeline starts before every import except time.
_STARTED = time.monotonic_ns(), time.thread_time()
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

if not __package__:
    sys.path.insert(0, str(Path(sys.argv[0]).resolve().parents[1]))
from lib.checkout_lock import run_cli  # noqa: E402

if __name__ == "__main__":
    run_cli(
        "parent.cli_impl",
        root_options=("--repo", "--state-dir", "--dispatcher-state-dir", "--parent"),
        finite_commands=("improvement-expire",),
        metrics="parent.metrics",
        metrics_env="PARENT_METRICS_FILE",
        started=_STARTED,
        # parent.forwarding.OWNERS: their arguments belong to board / herdr_labels.
        passthrough_commands=("board", "display"),
    )

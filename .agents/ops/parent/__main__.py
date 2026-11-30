"""Validate the tl launch before loading the CLI implementation."""

if __spec__ is None:  # Run by file path, not by tl (-m): refuse before any import.
    import sys

    sys.stderr.write(
        '{"error": "runtime_launch_refused", "code": "runtime_launcher_required", '
        '"detail": "started by file path; start with tl <entry>"}\n'
    )
    raise SystemExit(78)

import time

# The metrics timeline starts before every import except time.
_STARTED = time.monotonic_ns(), time.thread_time()
from runtime.entry import run  # noqa: E402

if __name__ == "__main__":
    run(
        "parent.cli_impl",
        metrics="parent.metrics",
        metrics_env="PARENT_METRICS_FILE",
        started=_STARTED,
    )

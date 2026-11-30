"""Validate the tl launch before loading the CLI implementation."""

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

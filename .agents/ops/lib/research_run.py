"""Validate the tl launch before loading the CLI implementation."""

if __spec__ is None:  # Run by file path, not by tl (-m): refuse before any import.
    import sys  # type: ignore[unreachable]

    sys.stderr.write(
        '{"error": "runtime_launch_refused", "code": "runtime_launcher_required", '
        '"detail": "started by file path; start with tl <entry>"}\n'
    )
    raise SystemExit(78)

from runtime.entry import run

if __name__ == "__main__":
    run("lib.research_run_impl")

"""Run with tl issues."""

if __spec__ is None:  # Run by file path, not by tl (-m): refuse before any import.
    import sys

    sys.stderr.write(
        '{"error": "runtime_launch_refused", "code": "runtime_launcher_required", '
        '"detail": "started by file path; start with tl <entry>"}\n'
    )
    raise SystemExit(78)

from .cli import main

if __name__ == "__main__":
    from runtime.entry import require

    require()
    raise SystemExit(main())

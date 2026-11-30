"""Print a safe, read-only JSON observation of common runner workers."""

from __future__ import annotations

if __spec__ is None:  # Run by file path, not by tl (-m): refuse before any import.
    import sys

    sys.stderr.write(
        '{"error": "runtime_launch_refused", "code": "runtime_launcher_required", '
        '"detail": "started by file path; start with tl <entry>"}\n'
    )
    raise SystemExit(78)

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__":  # Refuse a launch outside tl before any ops import.
    from runtime.entry import require

    require()

from .collector import collect_status  # noqa: E402
from .safety import StatusError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=int)
    parser.add_argument(
        "--repo", help="owner/repo; local registry filter, never gh repo view"
    )
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--dispatcher-state-dir", type=Path)
    parser.add_argument("--include-inactive", action="store_true")
    parser.add_argument(
        "--github", action="store_true", help="explicit GET-only GitHub snapshot"
    )
    parser.add_argument(
        "--stale-after",
        type=float,
        default=300,
        help="seconds without received events (default: 300)",
    )
    parser.add_argument("--tail-bytes", type=int, default=262144)
    parser.add_argument("--tool-limit", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        result = collect_status(**vars(args))
    except StatusError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

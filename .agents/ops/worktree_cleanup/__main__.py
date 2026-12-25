"""tl worktree-cleanup scan / cleanup [--dry-run]."""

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

if __name__ == "__main__":
    from runtime.entry import require

    require()

from lib.git_environment import common_directory  # noqa: E402
from runtime.context import repo_root  # noqa: E402

from .cleanup import Cleaner  # noqa: E402
from .storage import Busy, CleanupError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("scan", "cleanup"):
        command = commands.add_parser(name)
        command.add_argument("--repo", type=Path, default=repo_root())
        command.add_argument("--state-dir", type=Path)
        if name == "cleanup":
            command.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        cleaner = Cleaner(args.repo, directory=args.state_dir)
        if cleaner.common != common_directory(repo_root()):
            raise CleanupError(
                "--repo must share the launcher repository's Git directory"
            )
        code, report = cleaner.run(
            cleanup=args.command == "cleanup", dry_run=getattr(args, "dry_run", False)
        )
        print(json.dumps(report, ensure_ascii=True, indent=2))
        return code
    except (OSError, ValueError, CleanupError) as exc:
        print(json.dumps({"outcome": "failure", "error": str(exc)}), file=sys.stderr)
        return 3 if isinstance(exc, Busy) else 1


if __name__ == "__main__":
    raise SystemExit(main())

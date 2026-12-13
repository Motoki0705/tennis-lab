"""tl lead: one session owns one issue and integrates its workers' results.

The lead takes an issue, hands parts of the work to workers that return their
changes and findings directly, integrates them itself, and has the integrated
pull request reviewed once before it is merged. Every command prints one JSON
object. A refusal says why and what to do next.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

EPILOG = """\
流れ:
  start  → （作る ⇄ 確かめて説明する）→ review → merge → finish
  委任:  worker start / send / result / stop / list   (Codex。Claude サブエージェントは Agent tool)
  連絡:  board ...   表示: display ...                 (担当中の他のAIと人間)
手順と判断の基準は .agents/skills/lead-session/SKILL.md にある。
"""


def parser() -> argparse.ArgumentParser:
    # Import inside: each module keeps its own imports light, and --help must
    # finish before any external operation.
    from . import assignment, gate, review, workers

    root = argparse.ArgumentParser(
        prog="tl lead",
        description="1つのIssueを担当し、ワーカーの成果を自分で統合して、統合した版をレビューしてからマージする。",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = root.add_subparsers(dest="command", required=True, metavar="COMMAND")
    assignment.register(commands)
    workers.register(commands)
    review.register(commands)
    gate.register(commands)
    return root


def main(argv: list[str] | None = None) -> int:
    from .records import LeadError

    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] in ("board", "display"):
        from .assignment import forward

        return forward(arguments[0], arguments[1:])
    args = parser().parse_args(arguments)
    try:
        result: dict[str, Any] = args.handler(args)
    except LeadError as exc:
        refusal = {"status": "refused", "reason": exc.reason, "detail": exc.detail}
        if exc.next_step is not None:
            refusal["next"] = exc.next_step
        refusal.update(exc.extra)
        print(json.dumps(refusal, ensure_ascii=False, indent=2))
        return 2
    code = result.pop("exit_code", 0)
    if type(code) is not int:
        raise TypeError("exit_code must be an integer")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.stdout.flush()
    return code

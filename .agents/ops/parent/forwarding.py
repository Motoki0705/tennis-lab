"""Forward ``parent board`` and ``parent display`` to the CLIs that own them.

The parent entry is the single command a parent AI uses. The board and the
Herdr display keep their own responsibilities and CLIs: the arguments after the
operation name reach the owning ``main`` unchanged, and its output and exit
code are returned as they are. The parent's own common options do not apply,
because both owners locate the parent from the session identity and
``XDG_STATE_HOME``.
"""

from __future__ import annotations

import importlib
import sys

OWNERS = {"board": "board.__main__", "display": "herdr_labels.__main__"}
COMMON_OPTIONS = ("--repo", "--state-dir", "--dispatcher-state-dir", "--parent")


def forward(name: str, argv: list[str]) -> int:
    main = importlib.import_module(OWNERS[name]).main
    return int(main(argv))


def reject_common_options(name: str) -> int:
    print(
        f"parent {name}: 共通引数（{' / '.join(COMMON_OPTIONS)}）は使えない。"
        f"parent {name} <操作> の後に、その操作の引数を渡す。"
        f"操作の説明: parent {name} --help",
        file=sys.stderr,
    )
    return 2

"""Broken imports of repository names are found from source text alone."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_imports import check, main, unaccepted


def _write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def test_reports_each_import_of_a_missing_module_or_name(tmp_path: Path) -> None:
    _write(
        tmp_path,
        {
            "src/pkg/__init__.py": "",
            "src/pkg/model.py": "def prepare_prompt(): ...\n",
            "src/pkg/serve.py": (
                "from src.pkg.model import _prompt\n"
                "from .model import _prompt as relative\n"
                "import src.pkg.removed\n"
            ),
            "src/pkg/deep/worker.py": (
                "def run():\n    from ..model import _prompt\n"
                "from . import missing\n"
            ),
            "tests/support/helper.py": "from src.gone import Client\n",
        },
    )

    count, problems = check(tmp_path)

    assert count == 5
    assert problems == [
        "src/pkg/serve.py:1: src.pkg.model does not define _prompt",
        "src/pkg/serve.py:2: src.pkg.model does not define _prompt",
        "src/pkg/serve.py:3: module src.pkg.removed does not exist",
        "src/pkg/deep/worker.py:3: src.pkg.deep does not define missing",
        "src/pkg/deep/worker.py:2: src.pkg.model does not define _prompt",
        "tests/support/helper.py:1: module src.gone does not exist",
    ]


def test_accepts_every_way_a_module_can_define_a_name(tmp_path: Path) -> None:
    names = {
        "plain": "plain = 1",
        "first, second": "(first, [second]) = 1, [2]",
        "annotated": "annotated: int = 1",
        "function": "async def function(): ...",
        "Kind": "class Kind: ...",
        "alias": "import numpy as alias",
        "os": "import os.path",
        "guarded": "if True:\n    guarded = 1",
        "fallback": "try:\n    import x\nexcept ImportError:\n    fallback = None",
        "opened": "with open(__file__) as opened:\n    pass",
        "item": "for item in ():\n    pass",
        "walrus": "print(walrus := 1)",
        "late": "def set_late():\n    global late\n    late = 1",
        "matched": "match 1:\n    case _:\n        matched = 1",
    }
    _write(
        tmp_path,
        {
            "src/defined.py": "\n".join(names.values()),
            "src/use.py": "\n".join(
                f"from src.defined import {name}" for name in names
            ),
        },
    )

    assert check(tmp_path) == (2, [])


def test_accepts_submodules_dynamic_modules_and_other_packages(tmp_path: Path) -> None:
    _write(
        tmp_path,
        {
            "src/namespace/leaf.py": "value = 1\n",
            "src/dynamic.py": "def __getattr__(name): ...\n",
            "src/star.py": "from src.namespace.leaf import *\n",
            "scripts/use.py": (
                "import src.namespace\n"
                "from src import namespace\n"
                "from src.namespace import leaf\n"
                "from src.dynamic import anything\n"
                "from src.star import value\n"
                "from torch import missing\n"
                "from srcfoo import missing\n"
            ),
        },
    )

    assert check(tmp_path) == (4, [])


def test_accepted_files_must_still_be_broken() -> None:
    problems = [
        "tests/a.py:3: src.x does not define y",
        "tests/b.py:1: module src.z does not exist",
    ]

    assert unaccepted(problems, ["tests/a.py", "tests/fixed.py"]) == [
        "tests/b.py:1: module src.z does not exist",
        "tests/fixed.py: has no broken import; remove it from KNOWN_BROKEN",
    ]


@pytest.mark.parametrize(
    ("files", "code", "text"),
    [
        ({"src/a.py": "x = 1\n"}, 0, "Checked imports in 1 files: 0 broken"),
        ({"src/a.py": "from src.b import c\n"}, 1, "src/a.py:1: module src.b"),
        ({}, 2, "No Python files under"),
    ],
)
def test_command_reports_the_result_and_exit_code(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    files: dict[str, str],
    code: int,
    text: str,
) -> None:
    _write(tmp_path, files)

    assert main(["--root", str(tmp_path), "--workers", "1"]) == code

    output = capsys.readouterr()
    assert text in output.out + output.err

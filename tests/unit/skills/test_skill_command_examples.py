"""Every Drive and Colab command in the documents has to be accepted as written."""

from __future__ import annotations

import importlib
import os
import re
import shlex
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = {
    "drive.py": REPO / ".agents/skills/tennis-drive/scripts/drive.py",
    "colab.py": REPO / ".agents/skills/tennis-colab/scripts/colab.py",
}
SEPARATORS = "();<>|&\n"
Command = tuple[str, list[str]]


def _documents() -> list[Path]:
    found = [REPO / "AGENTS.md"]
    for folder in (".agents", "docs", "src"):
        found += sorted((REPO / folder).rglob("*.md"))
    return [
        path
        for path in found
        if re.search(r"\b(?:drive|colab)\.py\b", path.read_text(encoding="utf-8"))
    ]


def _fenced(text: str) -> Iterator[Command]:
    """Yield the script and the arguments of each command in the shell examples."""
    for block in re.findall(r"^[ \t]*```(?:bash|sh)\n(.*?)```", text, re.M | re.S):
        lexer = shlex.shlex(
            block.replace("\\\n", " "), posix=True, punctuation_chars=SEPARATORS
        )
        lexer.whitespace = " \t\r"
        lexer.whitespace_split = True
        command: Command | None = None
        for token in [*lexer, "\n"]:
            if command is not None:
                if not set(token) <= set(SEPARATORS):
                    command[1].append(token)
                    continue
                yield command
                command = None
            if token.endswith(tuple(f"/{name}" for name in SCRIPTS)):
                command = token, []


def _inline(text: str) -> Iterator[Command]:
    """Yield commands that a sentence mentions, such as `drive.py list`."""
    for mention in re.findall(r"`([^`\n]+)`", text):
        for part in mention.split("&&"):
            words = shlex.split(part)
            known = len(words) > 1 and Path(words[0]).name in SCRIPTS
            if known and not words[1].startswith("<"):
                yield words[0], words[1:]


@pytest.fixture
def parsers(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Callable[[list[str]], object]]:
    for script in SCRIPTS.values():
        monkeypatch.syspath_prepend(str(script.parent))
    drive = importlib.import_module("drive")
    colab = importlib.import_module("colab")
    return {
        "drive.py": drive.build_parser().parse_args,
        "colab.py": colab.parse_command_line,
    }


@pytest.mark.parametrize(
    "document", _documents(), ids=lambda path: str(path.relative_to(REPO))
)
def test_documented_commands_are_accepted(
    document: Path, parsers: dict[str, Callable[[list[str]], object]]
) -> None:
    text = document.read_text(encoding="utf-8")
    for script, words in _fenced(text):
        name = Path(script).name
        # The examples start the script directly, from the root of a checkout.
        assert not script.startswith(".agents/") or REPO / script == SCRIPTS[name]
        parsers[name](words)
    for script, words in _inline(text):
        name = Path(script).name
        commands = importlib.import_module(name.removesuffix(".py")).build_parser()
        assert words[0] in commands.commands, f"unknown command: {words}"
        known = commands.commands[words[0]]._option_string_actions
        own = words[: words.index("--")] if "--" in words else words
        unknown = {word for word in own if word.startswith("--")} - set(known)
        assert not unknown, f"unknown options of {words[0]}: {unknown}"


@pytest.mark.usefixtures("parsers")
@pytest.mark.parametrize("name", SCRIPTS)
def test_the_skill_shows_commands_that_start_as_written(name: str) -> None:
    skill = SCRIPTS[name].parents[1]
    documents = [skill / "SKILL.md", *sorted((skill / "references").glob("*.md"))]
    shown = [
        words[0]
        for document in documents
        for script, words in _fenced(document.read_text(encoding="utf-8"))
        if Path(script).name == name
    ]
    assert os.access(SCRIPTS[name], os.X_OK)
    module = importlib.import_module(name.removesuffix(".py"))
    assert set(shown) == set(module.build_parser().commands), "undocumented commands"

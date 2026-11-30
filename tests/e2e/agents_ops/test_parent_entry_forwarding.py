"""``parent board`` and ``parent display`` behave exactly like the owning CLIs.

The parent entry is the single command named in skills and guidance, while the
board and Herdr display keep their own CLIs. Each case runs the same operation
through both entries in fresh processes and compares exit code, stdout and
stderr byte for byte. A warm-up call first applies any state change an
operation makes (read marks, display metadata), so both compared calls start
from the same state.
"""

from __future__ import annotations

import ast
import importlib
import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.e2e.agents_ops.test_board import OPS
from tests.e2e.agents_ops.test_board import board as board
from tests.e2e.agents_ops.test_board_messages import World, make_world
from tests.e2e.agents_ops.test_herdr_labels import Labels
from tests.e2e.agents_ops.test_herdr_labels import labels as labels

DIRECT = {"board": "board", "display": "herdr_labels"}
# Both public parent entries go through the checkout guard before cli_impl.
ENTRIES = ("parent", "parent.cli")


def run(
    module: str, args: tuple[str, ...], env: dict[str, str], cwd: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        env={**env, "PYTHONPATH": str(OPS)},
        cwd=cwd,
        text=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        check=False,
        timeout=60,
    )


def outcome(result: subprocess.CompletedProcess[str]) -> tuple[int, str, str]:
    return result.returncode, result.stdout, result.stderr


def assert_same(
    name: str,
    args: tuple[str, ...],
    env: dict[str, str],
    cwd: Path,
    *,
    warm_up: bool = False,
    entry: str = "parent",
) -> subprocess.CompletedProcess[str]:
    if warm_up:
        run(DIRECT[name], args, env, cwd)
    unified = run(entry, (name, *args), env, cwd)
    direct = run(DIRECT[name], args, env, cwd)
    assert outcome(unified) == outcome(direct)
    assert "Traceback" not in unified.stderr
    return unified


@pytest.fixture
def world(board: SimpleNamespace, labels: Labels) -> World:
    value = make_world(board, labels)
    for parent in (1, 2, 3):
        value.live_parent(parent)
    return value


@pytest.mark.parametrize(
    ("args", "code"),
    [
        (("--help",), 0),
        (("post", "--help"), 0),
        ((), 2),
        (("bogus",), 2),
        (("post", "--kind", "question"), 2),
        (("ack", "--post", "x", "--state", "maybe"), 2),
        (("whoami",), 0),
        (("agents",), 0),
        (("inbox",), 0),
        (("inbox", "--unread"), 0),
        (("status",), 0),
        (("receipts",), 0),
        (("read", "0" * 32), 2),
        (("web",), 75),
        (("rename", "--parent", "99"), 2),
    ],
    ids=lambda value: " ".join(value) if isinstance(value, tuple) else str(value),
)
def test_board_operations_match_the_board_cli(
    world: World, args: tuple[str, ...], code: int
) -> None:
    result = assert_same("board", args, world.env(1), world.labels.root)
    assert result.returncode == code
    assert result.stdout or result.stderr


@pytest.mark.parametrize("operation", ["read", "thread"])
def test_board_reads_of_an_existing_post_match_the_board_cli(
    world: World, operation: str
) -> None:
    post = world.post()
    reader = world.env(2)
    result = assert_same(
        "board", (operation, post["id"]), reader, world.labels.root, warm_up=True
    )
    assert result.returncode == 0 and post["id"] in result.stdout


def test_board_changes_through_the_parent_entry_are_the_board_state(
    world: World, tmp_path: Path
) -> None:
    body = tmp_path / "question.md"
    body.write_text("Is the dependency merged?\n", encoding="utf-8")
    recipient = world.assignments[2].name
    sent = run(
        "parent",
        (
            "board",
            "post",
            "--to",
            recipient,
            "--kind",
            "question",
            "--subject",
            "Dependency",
            "--body-file",
            str(body),
        ),
        world.env(1),
        world.labels.root,
    )
    assert sent.returncode == 0, sent.stderr
    post = json.loads(sent.stdout)["post"]
    unread = json.loads(
        run("board", ("inbox", "--unread"), world.env(2), world.labels.root).stdout
    )
    assert post["id"] in json.dumps(unread)
    acked = run(
        "parent",
        ("board", "ack", "--post", post["id"], "--state", "accepted"),
        world.env(2),
        world.labels.root,
    )
    assert acked.returncode == 0, acked.stderr
    status = json.loads(
        run("board", ("status",), world.env(1), world.labels.root).stdout
    )
    row = next(item for item in status["posts"] if item["id"] == post["id"])
    assert [r["response_state"] for r in row["recipients"]] == ["accepted"]


@pytest.mark.parametrize(
    ("args", "code", "warm_up"),
    [
        (("--help",), 0, False),
        (("bind", "--help"), 0, False),
        ((), 2, False),
        (("bogus",), 2, False),
        (("bind", "--pane", "w1:p1"), 2, False),
        (("sync",), 0, True),
        (("sync", "--parent", "1"), 0, True),
        (("sync", "--parent", "2"), 2, False),
        (("clear",), 0, True),
    ],
    ids=lambda value: " ".join(value) if isinstance(value, tuple) else str(value),
)
def test_display_operations_match_the_herdr_labels_cli(
    labels: Labels, args: tuple[str, ...], code: int, warm_up: bool
) -> None:
    labels.set_registry({"o/r#1": labels.owner()})
    result = assert_same("display", args, labels.env, labels.root, warm_up=warm_up)
    assert result.returncode == code
    assert result.stdout or result.stderr


def test_display_without_a_configured_destination_matches_the_cli(
    labels: Labels,
) -> None:
    labels.set_registry({"o/r#1": labels.owner()})
    env = {k: v for k, v in labels.env.items() if not k.startswith("HERDR_")}
    result = assert_same("display", ("sync",), env, labels.root)
    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "not_configured"


# Owner arguments that look like abbreviations of the parent's common options
# (--re: --repo, --pa: --parent, --st: --state-dir, --di: --dispatcher-state-dir),
# or that would leave a common option without its value.
OWNER_ARGUMENTS_LIKE_COMMON_OPTIONS = [
    ("board", ("react", "--post", "{post}", "--emoji", "+1", "--re")),
    ("board", ("react", "--post", "{post}", "--emoji", "+1", "--remove")),
    ("board", ("ack", "--post", "{post}", "--st", "accepted")),
    ("board", ("inbox", "--re")),
    ("board", ("inbox", "--st")),
    ("board", ("rename", "--pa")),
    ("board", ("rename", "--parent")),
    ("board", ("--help", "--repo")),
    ("board", ("post", "--help", "--di")),
    ("board", ("read", "{post}", "--parent")),
    ("display", ("sync", "--help", "--parent")),
    ("display", ("sync", "--pa")),
    ("display", ("sync", "--pa", "1")),
    ("display", ("sync", "--parent=1")),
    ("display", ("--help", "--st")),
    ("display", ("bind", "--help", "--re")),
    ("display", ("clear", "--di")),
]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    ("name", "args"),
    OWNER_ARGUMENTS_LIKE_COMMON_OPTIONS,
    ids=[
        f"{name} {' '.join(args)}" for name, args in OWNER_ARGUMENTS_LIKE_COMMON_OPTIONS
    ],
)
def test_public_entries_leave_owner_arguments_to_the_owner(
    world: World, entry: str, name: str, args: tuple[str, ...]
) -> None:
    """The checkout guard must not read arguments after board / display."""
    post = world.post()
    concrete = tuple(value.format(post=post["id"]) for value in args)
    env = world.env(2)
    if name == "display":
        world.labels.set_registry({"o/r#1": world.labels.owner()})
        env = world.labels.env
    assert_same(name, concrete, env, world.labels.root, warm_up=True, entry=entry)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("name", ["board", "display"])
@pytest.mark.parametrize("rest", [["status", "--re"], ["--help", "--parent"], []])
def test_public_entries_reject_common_options_before_board_or_display(
    labels: Labels, entry: str, name: str, rest: list[str]
) -> None:
    result = run(entry, ("--parent", "1", name, *rest), labels.env, labels.root)
    assert result.returncode == 2
    assert result.stdout == ""
    assert f"parent {name}: 共通引数" in result.stderr


@pytest.mark.parametrize("entry", ENTRIES)
def test_public_entries_keep_the_guard_parsing_of_other_operations(
    labels: Labels, entry: str
) -> None:
    """Other operations still meet the guard's common-option parsing first."""
    result = run(entry, ("--parent", "1", "status", "--re"), labels.env, labels.root)
    assert result.returncode == 2
    assert result.stdout == ""
    assert "argument --repo: expected one argument" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("entry", ENTRIES)
def test_public_entries_pass_through_exactly_the_forwarded_operations(
    parent_cli: Any, entry: str
) -> None:
    """Entries cannot import forwarding before the guard, so pin the copy."""
    source = OPS / (entry.replace(".", "/") + ".py")
    if entry == "parent":
        source = OPS / "parent/__main__.py"
    (call,) = [
        node
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "run_cli"
    ]
    keywords = {item.arg: item.value for item in call.keywords}
    forwarding = importlib.import_module("parent.forwarding")
    passthrough = ast.literal_eval(keywords["passthrough_commands"])
    assert passthrough == tuple(forwarding.OWNERS)


@pytest.fixture
def parent_cli(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(OPS))
    return importlib.import_module("parent.cli_impl")


@pytest.mark.parametrize(
    ("name", "owner", "args"),
    [
        ("board", "board.__main__", ["rename", "--parent", "1"]),
        ("board", "board.__main__", ["--help"]),
        ("board", "board.__main__", ["ack", "--post", "-", "--state", "done"]),
        ("board", "board.__main__", []),
        ("display", "herdr_labels.__main__", ["sync", "--parent", "42"]),
        ("display", "herdr_labels.__main__", ["--state-dir", "x"]),
    ],
)
def test_parent_entry_passes_arguments_and_exit_code_unchanged(
    parent_cli: Any,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    owner: str,
    args: list[str],
) -> None:
    calls: list[list[str]] = []

    def owner_main(argv: list[str]) -> int:
        calls.append(list(argv))
        return 37

    monkeypatch.setattr(importlib.import_module(owner), "main", owner_main)
    stdin = io.StringIO("left for the owner\n")
    monkeypatch.setattr(sys, "stdin", stdin)
    assert parent_cli.main([name, *args]) == 37
    assert calls == [args]
    assert stdin.read() == "left for the owner\n"


@pytest.mark.parametrize(
    "prefix",
    [
        ["--parent", "1"],
        ["--repo", "o/r"],
        ["--state-dir", "state"],
        ["--dispatcher-state-dir", "state"],
    ],
)
@pytest.mark.parametrize(
    ("name", "owner"),
    [("board", "board.__main__"), ("display", "herdr_labels.__main__")],
)
@pytest.mark.parametrize("rest", [["status"], ["--help"], []])
def test_common_options_before_board_or_display_are_rejected(
    parent_cli: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    prefix: list[str],
    name: str,
    owner: str,
    rest: list[str],
) -> None:
    def owner_main(argv: list[str]) -> int:
        raise AssertionError(f"{owner} must not run: {argv}")

    monkeypatch.setattr(importlib.import_module(owner), "main", owner_main)
    assert parent_cli.main([*prefix, name, *rest]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"parent {name}: 共通引数" in captured.err
    assert f"parent {name} --help" in captured.err


def test_unknown_arguments_of_parent_operations_still_fail(
    parent_cli: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        parent_cli.main(["--parent", "1", "status", "--bogus"])
    assert stopped.value.code == 2
    assert "unrecognized arguments: --bogus" in capsys.readouterr().err

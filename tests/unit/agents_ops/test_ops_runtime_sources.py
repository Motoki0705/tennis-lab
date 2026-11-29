"""Keep repository selection and launcher coverage out of module-local guesses."""

from __future__ import annotations

import ast
import json
from pathlib import Path, PurePosixPath

import pytest

ROOT = Path(__file__).resolve().parents[3]
OPS = ROOT / ".agents/ops"


def _ascents(node: ast.expr, aliases: dict[str, int]) -> int | None:
    if isinstance(node, ast.Name):
        return 0 if node.id == "__file__" else aliases.get(node.id)
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        parent = _ascents(node.value, aliases)
        return None if parent is None else parent + 1
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "parents"
        and isinstance(node.slice, ast.Constant)
        and type(node.slice.value) is int
    ):
        parent = _ascents(node.value.value, aliases)
        return None if parent is None else parent + node.slice.value + 1
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in {
            "resolve",
            "absolute",
            "with_name",
            "with_suffix",
        }:
            return _ascents(func.value, aliases)
        if node.args and (
            isinstance(func, ast.Name)
            and func.id in {"Path", "str", "dirname", "abspath", "realpath"}
            or isinstance(func, ast.Attribute)
            and func.attr in {"Path", "dirname", "abspath", "realpath"}
        ):
            value = _ascents(node.args[0], aliases)
            return (
                None
                if value is None
                else value + (ast.unparse(func).split(".")[-1] == "dirname")
            )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        base = _ascents(node.left, aliases)
        if (
            base is not None
            and isinstance(node.right, ast.Constant)
            and isinstance(node.right.value, str)
        ):
            parts = PurePosixPath(node.right.value).parts
            return base + sum(1 if part == ".." else -1 for part in parts)
    return None


def _repo_guesses(source: str, path: Path) -> list[str]:
    tree = ast.parse(source)
    aliases: dict[str, int] = {}
    assignments = sorted(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.Assign, ast.AnnAssign))
        ),
        key=lambda node: node.lineno,
    )
    for node in assignments:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if (
            node.value is not None
            and (depth := _ascents(node.value, aliases)) is not None
        ):
            for target in targets:
                if isinstance(target, ast.Name):
                    aliases[target.id] = depth
    violations = []
    for expr in ast.walk(tree):
        if (
            isinstance(expr, ast.expr)
            and (depth := _ascents(expr, aliases)) is not None
            and depth >= len(path.parts)
        ):
            if path == Path(".agents/ops/runtime/context.py") and ast.unparse(expr) in {
                "Path(__file__).resolve().parents[3]",
                "_CHECKOUT_ROOT",
            }:
                continue
            violations.append(f"{path}:{expr.lineno}: {ast.unparse(expr)}")
    return violations


@pytest.mark.parametrize(
    "source",
    [
        "repo = Path(__file__).resolve().parents[3]",
        "ops = Path(__file__).parent.parent\nrepo = ops.parent.parent",
        "asset = Path(__file__).with_name('prompt.md')\nrepo = asset.parents[3]",
        "repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))",
    ],
)
def test_source_guard_catches_repo_root_guesses(source: str) -> None:
    assert _repo_guesses(source, Path(".agents/ops/package/module.py"))


def test_checkout_fallback_is_concentrated_in_runtime_context() -> None:
    violations = [
        site
        for path in OPS.rglob("*.py")
        if "__file__" in (source := path.read_text())
        for site in _repo_guesses(source, path.relative_to(ROOT))
    ]
    assert not violations, "\n".join(violations)


def test_all_run_cli_wrappers_have_a_runtime_entry() -> None:
    table = json.loads((OPS / "runtime/entries.json").read_bytes())
    modules = {row["module"] for row in table["entries"].values()}
    for path in OPS.rglob("*.py"):
        source = path.read_text()
        if "run_cli(" not in source:
            continue
        if not any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "run_cli"
            for node in ast.walk(ast.parse(source))
        ):
            continue
        relative = path.relative_to(OPS).with_suffix("").as_posix()
        module = (
            relative.replace("/", ".")
            .removesuffix(".__main__")
            .removeprefix("ops-report.")
        )
        if module.startswith("review."):
            module = f"lib.ops_{module}"
        assert module in modules, str(path.relative_to(ROOT))

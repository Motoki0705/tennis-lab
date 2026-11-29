"""Keep repository selection and launcher coverage out of module-local guesses."""

from __future__ import annotations

import ast
import importlib
import json
import sys
from importlib.metadata import packages_distributions
from pathlib import Path, PurePosixPath

import pytest

ROOT = Path(__file__).resolve().parents[3]
OPS = ROOT / ".agents/ops"


def _local_component(node: ast.expr, *, leaf: bool = False) -> bool:
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        return False
    path = PurePosixPath(node.value)
    return (
        bool(path.parts)
        and not path.is_absolute()
        and ".." not in path.parts
        and (not leaf or "/" not in node.value)
    )


def _asset_expression(
    node: ast.expr, parents: dict[ast.AST, ast.AST], *, source_file: bool
) -> tuple[bool, ast.expr | None]:
    """Walk a whitelist of path operations on an asset or its source file."""
    while (outer := parents.get(node)) is not None:
        if isinstance(outer, ast.Attribute) and outer.value is node:
            if outer.attr == "parent" and source_file:
                node, source_file = outer, False
                continue
            call = parents.get(outer)
            if not isinstance(call, ast.Call) or call.func is not outer:
                return False, node
            if outer.attr in {"resolve", "absolute"} and not (
                call.args or call.keywords
            ):
                node = call
                continue
            if outer.attr == "with_name" and len(call.args) == 1 and not call.keywords:
                if not _local_component(call.args[0], leaf=True):
                    return False, call
                node, source_file = call, False
                continue
            if (
                outer.attr == "joinpath"
                and call.args
                and not call.keywords
                and all(map(_local_component, call.args))
            ):
                node, source_file = call, False
                continue
            if (
                outer.attr == "glob"
                and len(call.args) == 1
                and not call.keywords
                and _local_component(call.args[0])
            ):
                return True, None
            if outer.attr in {"read_bytes", "read_text", "is_relative_to"}:
                return True, None
            return False, node
        if isinstance(outer, ast.BinOp):
            if (
                outer.left is not node
                or not isinstance(outer.op, ast.Div)
                or not _local_component(outer.right)
            ):
                return False, outer
            node, source_file = outer, False
            continue
        if isinstance(outer, ast.Subscript):
            return False, outer
        if isinstance(outer, ast.Call):
            function = ast.unparse(outer.func)
            if function in {"str", "Path"} and outer.args == [node] and not outer.keywords:
                node = outer
                continue
            # Existing consumers of local assets and the standalone import path.
            if function in {
                "OutputSchema",
                "TrustedCheckout",
                "_display_settings",
                "bind",
                "read_pins",
                "resolve",
                "shutil.copyfile",
                "sys.path.insert",
            }:
                return True, None
            return False, outer
        if isinstance(outer, ast.keyword):
            call = parents.get(outer)
            return (
                outer.arg == "default"
                and isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "add_argument"
            ), node
        if isinstance(outer, ast.BoolOp) and isinstance(outer.op, ast.Or):
            node = outer
            continue
        if isinstance(outer, ast.expr) and not isinstance(outer, (ast.List, ast.Starred)):
            return False, outer
        break
    return True, node


def _repo_guesses(source: str, path: Path) -> list[str]:
    tree = ast.parse(source)
    nodes = list(ast.walk(tree))
    parents = {child: node for node in nodes for child in ast.iter_child_nodes(node)}
    checkout_fallback = {
        child
        for assignment in tree.body
        if path == Path(".agents/ops/runtime/context.py")
        and ast.unparse(assignment)
        == "_CHECKOUT_ROOT = Path(__file__).resolve().parents[3]"
        for child in ast.walk(assignment)
    }
    violations: list[str] = []
    aliases: set[str] = set()

    def check(root: ast.expr, *, source_file: bool) -> None:
        allowed, end = _asset_expression(root, parents, source_file=source_file)
        if not allowed:
            violations.append(f"{path}:{root.lineno}: {ast.unparse(end or root)}")
        elif end is not None and isinstance(
            assignment := parents.get(end), (ast.Assign, ast.AnnAssign)
        ):
            targets = (
                assignment.targets
                if isinstance(assignment, ast.Assign)
                else [assignment.target]
            )
            aliases.update(
                target.id for target in targets if isinstance(target, ast.Name)
            )

    for node in nodes:
        if isinstance(node, ast.Attribute) and node.attr == "__file__":
            violations.append(f"{path}:{node.lineno}: {ast.unparse(node)}")
        if not isinstance(node, ast.Name) or node.id != "__file__":
            continue
        origin = parents[node]
        if not isinstance(origin, ast.Call) or ast.unparse(origin) != "Path(__file__)":
            violations.append(f"{path}:{node.lineno}: {ast.unparse(origin)}")
            continue
        if origin in checkout_fallback:
            continue
        check(origin, source_file=True)

    untested = {
        node
        for node in nodes
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    while current := {node for node in untested if node.id in aliases}:
        untested -= current
        for node in current:
            check(node, source_file=False)
    return violations


@pytest.mark.parametrize(
    "source",
    [
        "repo = Path(__file__).resolve().parents[3]",
        "ops = Path(__file__).parent.parent\nrepo = ops.parent.parent",
        "asset = Path(__file__).with_name('prompt.md')\nrepo = asset.parents[3]",
        "repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))",
        "levels = 3\nrepo = Path(__file__).resolve().parents[levels]",
        "repo = Path(__file__).resolve().parent.parent",
        "assets = Path(__file__).with_name('assets')\nrepo = assets.joinpath('..').resolve()",
        "repo = Path(__file__).resolve().parent.joinpath('..', '..').resolve()",
        "ops = Path(__file__).resolve().parents[1]\nrepo = ops.joinpath('..', '..').resolve()",
        "repo = Path(Path(__file__).parent, '..', '..')",
        "repo = os.path.dirname(str(Path(__file__).parent))",
    ],
)
def test_source_guard_catches_repo_root_guesses(source: str) -> None:
    assert _repo_guesses(source, Path(".agents/ops/package/module.py"))


def test_source_guard_allows_same_directory_assets() -> None:
    source = """
config = Path(__file__).with_name('config.toml')
schema = Path(__file__).resolve().parent / 'assets/schema.json'
data = schema.read_bytes()
file = Path(__file__).with_name('web').joinpath('site.js')
"""
    assert not _repo_guesses(source, Path(".agents/ops/package/module.py"))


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


def test_runtime_lock_covers_external_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(OPS))
    dependencies = importlib.import_module("runtime.dependencies")
    locked = dependencies.locked_versions(ROOT)
    local = {"src"}
    for root in (OPS, OPS / "lib", OPS / "ops-report"):
        local.update(path.stem for path in root.glob("*.py"))
        local.update(
            path.name
            for path in root.iterdir()
            if path.is_dir() and any(path.glob("*.py"))
        )
    external: dict[str, set[str]] = {}
    for path in OPS.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                top = name.partition(".")[0]
                if top not in local and top not in sys.stdlib_module_names:
                    external.setdefault(top, set()).add(str(path.relative_to(OPS)))

    distributions = packages_distributions()
    missing = {
        name: sorted(sites)
        for name, sites in external.items()
        if not any(
            package.lower().replace("_", "-") in locked
            for package in distributions.get(name, [])
        )
    }
    assert not missing, (
        f"ops imports missing from the checked dependency closure: {missing}"
    )

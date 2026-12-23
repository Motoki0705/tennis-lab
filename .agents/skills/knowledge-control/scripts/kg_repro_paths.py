#!/usr/bin/env python
"""Check that every run's repro.sh references only scripts it can reproduce.

A script reference (``*.py``/``*.sh``/``*.yaml``/``*.yml`` file, ``python -m``
module, or ``PYTHONPATH`` entry) is reproducible when it is

- saved in a run bundle (``$SCRIPT_DIR/...`` or ``knowledge/runs/<run>/...``),
- tracked by git at the checked-out commit (HEAD by default), or at the
  verified measurement revision for a byte-identical historical script and path,
- added by the bundle's ``uncommitted.patch``, or
- an explicitly supported tool module pinned in that commit's ``uv.lock``, or
- a checkout of this repository itself (a ``PYTHONPATH`` of the repo root), or
- a native-only import directory inventoried in ``native-imports.json`` and
  rebuilt by a bundled script called before the original command.

Anything else (``/tmp``, ``outputs/``, an untracked build) is reported. Data
and checkpoint arguments are inputs, not scripts, and are not checked. A missing
reference is an ERROR (exit 1); a reference at a commit absent from this clone
is a WARN unless ``--strict``. ``KNOWLEDGE_DIR`` selects another knowledge root.

Usage:
    .venv/bin/python .agents/skills/knowledge-control/scripts/kg_repro_paths.py [--json] [--strict]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

from kg_lib import repo_root

SCRIPT_SUFFIXES = (".py", ".sh", ".yaml", ".yml")
COMMAND_MARKER = "# --- original training command ---"
# Import names of external CLIs used by recorded runs, with their distributions.
# Unknown modules still have to resolve to repository or saved patch source.
LOCKED_TOOL_MODULES = {"pytest": "pytest"}
# Checkouts of this repository under other names (worktrees, earlier clones).
CHECKOUT_PATTERNS = (
    re.compile(r"^/home/[^/]+/projects/tennis-lab/\.claude/worktrees/[^/]+/?(?P<rel>.*)$"),
    re.compile(r"^/home/[^/]+/projects/tennis-lab-worktrees/[^/]+/?(?P<rel>.*)$"),
    re.compile(r"^/home/[^/]+/projects/tennis-lab/?(?P<rel>.*)$"),
)
# Shell spellings of the repository root inside a repro.sh (it cds there first).
ROOT_VARIABLES = ("$PWD", "${PWD}", "$REPO", "${REPO}", "$root", "${root}", "$task_repo_root", "${task_repo_root}")
# Spellings of the run bundle directory.
BUNDLE_VARIABLES = ("$SCRIPT_DIR", "${SCRIPT_DIR}", "$bundle", "${bundle}")
TEMPORARY_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)=\"?\$\(mktemp\b", re.MULTILINE)
CHECKOUT = re.compile(r"^ *(?:git checkout|git -C \S+ worktree add --detach \S+) ([0-9a-f]{7,40})\b", re.MULTILINE)


@dataclass(frozen=True)
class Finding:
    run: str
    reference: str
    kind: str
    status: str
    detail: str


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)


def _tracked(root: Path, commit: str, relative: str) -> bool | None:
    """Whether ``relative`` exists at ``commit``; ``None`` when the commit is unknown."""
    if _git(root, "cat-file", "-e", f"{commit}^{{commit}}").returncode:
        return None
    return _git(root, "cat-file", "-e", f"{commit}:{relative}").returncode == 0


def _patched(run_dir: Path) -> set[str]:
    patch = run_dir / "uncommitted.patch"
    if not patch.is_file():
        return set()
    return {line[6:].strip() for line in patch.read_text(errors="replace").splitlines() if line.startswith("+++ b/")}


def _command(text: str) -> str:
    return text.split(COMMAND_MARKER, 1)[1] if COMMAND_MARKER in text else text


def _references(command: str) -> list[tuple[str, str]]:
    """``(kind, value)`` script references of one shell command."""
    found: list[tuple[str, str]] = []
    for line in command.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            tokens = shlex.split(line, comments=True, posix=True)
        except ValueError:
            tokens = line.split()
        for index, token in enumerate(tokens):
            if token.startswith("PYTHONPATH="):
                for entry in re.sub(r"\$\{PYTHONPATH:\+:?\$PYTHONPATH\}|\$\{?PYTHONPATH\}?", "", token.removeprefix("PYTHONPATH=")).split(":"):
                    if entry.rstrip("/") not in ("", ".", *ROOT_VARIABLES):
                        found.append(("pythonpath", entry))
                continue
            if token == "-m" and index + 1 < len(tokens):
                found.append(("module", tokens[index + 1]))
                continue
            value = token.split("=", 1)[1] if "=" in token and not token.startswith(("/", ".", "$")) else token
            interpreted = index > 0 and Path(tokens[index - 1]).name.startswith(("python", "bash"))
            if value.endswith(SCRIPT_SUFFIXES) and ("/" in value or interpreted):
                found.append(("file", value))
    return found


def _module_paths(module: str) -> tuple[str, ...]:
    base = module.replace(".", "/")
    return (f"{base}.py", f"{base}/__main__.py")


def _locked_tool(root: Path, commit: str, module: str) -> str | None:
    distribution = LOCKED_TOOL_MODULES.get(module)
    if distribution is None:
        return None
    lock = _git(root, "show", f"{commit}:uv.lock")
    if lock.returncode:
        return None
    for package in tomllib.loads(lock.stdout).get("package", []):
        if (
            package.get("name") == distribution
            and package.get("version")
            and package.get("source", {}).get("registry")
        ):
            return f"{distribution}=={package['version']} pinned in uv.lock at {commit[:8]}"
    return None


# These archived scripts require the caller to supply the measured checkout.
# #2931 checks REV with a path-limited diff. #2933 checks HEAD against candidate.
# Entries bind the original repro.sh bytes to the measured revision and exact files.
PROFILE_DRIVER = "tests/benchmarks/agents_ops/parent_profile.py"
MEASURED_SOURCES = {
    "run-i2931-parent-cli-profile-baseline": (
        "c106afcc6fa19410512dd1c9ca011cb01f6e940d88b2729d148e7e3172552fea",
        "a5af0599318a481af9ec89f349f51fd13a5bf938",
        (PROFILE_DRIVER, ".agents/ops/parent/__main__.py"),
    ),
    "run-i2933-parent-registry-rust-comparison": (
        "b1a3213aec17d6b466abf314df3352debfecd1005321721af7155aa48604d0ec",
        "5045137437889a52b68cbe2cda3975b9bfb7e140",
        (PROFILE_DRIVER,),
    ),
    "run-i2933-registry-after-board-name-optimization": (
        "6cd628601356945b9334a807404191a27def05398558b347c33e00572e331a53",
        "74d8a17b2b3d79046774b7af9db11d4a576e96ac",
        (PROFILE_DRIVER,),
    ),
    "run-i2933-registry-after-runtime-cutover": (
        "0d89bc8b731beee909de350c6f91f66c8da8c1c69f242e756c16021be7e98ba9",
        "72e0e6a51371c74237679cd3a86aa76cb7551641",
        (PROFILE_DRIVER,),
    ),
    "run-i2933-registry-review-final": (
        "90b9909310f92842e554dddfc12e4ba99787321608409afdd18586f22e69c463",
        "e3213821d856a14bf0eeda975fbc44fe460d31ff",
        (PROFILE_DRIVER,),
    ),
}


def check_run(root: Path, repro: Path) -> list[Finding]:
    source = repro.read_bytes()
    text = source.decode()
    run_dir = repro.parent
    checkout = CHECKOUT.search(text)
    commit = checkout.group(1) if checkout else "HEAD"
    measured = MEASURED_SOURCES.get(run_dir.name)
    if measured and (
        repro.resolve() != root.resolve() / "knowledge/runs" / run_dir.name / "repro.sh"
        or hashlib.sha256(source).hexdigest() != measured[0]
    ):
        measured = None
    patched = _patched(run_dir)
    temporary = {match.group("name") for match in TEMPORARY_ASSIGNMENT.finditer(text)}
    findings: list[Finding] = []
    try:
        native = _native_imports(root, run_dir, commit, patched, text)
    except (OSError, ValueError, TypeError, KeyError) as error:
        native = {}
        findings.append(Finding(run_dir.name, "native-imports.json", "native_build", "missing", str(error)))
    for kind, value in _references(_command(text)):
        if kind == "pythonpath" and value.rstrip("/") in native:
            status, detail = native[value.rstrip("/")]
        elif any(value.startswith((f"${name}", f"${{{name}}}")) for name in temporary):
            status, detail = "ok", "generated by the repro.sh in a temporary directory"
        else:
            revision = measured[1] if measured and kind == "file" and value in measured[2] else commit
            status, detail = _resolve(root, run_dir, revision, patched, kind, value)
        findings.append(Finding(run_dir.name, value, kind, status, detail))
    return findings


def _in_repository(root: Path, commit: str, patched: set[str], relative: str) -> tuple[str, str]:
    if relative in patched:
        return "ok", "added by the saved uncommitted.patch"
    if relative.startswith("knowledge/runs/"):
        return ("ok", "saved in a run bundle") if (root / relative).exists() else ("missing", "not in the named run bundle")
    tracked = _tracked(root, commit, relative)
    if tracked is None:
        return "unverifiable", f"target commit {commit} is not in this repository"
    return ("ok", f"tracked at {commit[:8]}") if tracked else ("missing", f"not tracked at {commit[:8]} (untracked or generated file)")


def _resolve(root: Path, run_dir: Path, commit: str, patched: set[str], kind: str, value: str) -> tuple[str, str]:
    if kind == "module":
        results = [_in_repository(root, commit, patched, relative) for relative in _module_paths(value)]
        for result in results:
            if result[0] == "ok":
                return result
        locked_tool = _locked_tool(root, commit, value)
        return ("ok", locked_tool) if locked_tool is not None else results[0]
    for variable in ROOT_VARIABLES:
        if value.startswith(f"{variable}/"):
            value = value.removeprefix(f"{variable}/")
    for variable in BUNDLE_VARIABLES:
        if value.startswith(f"{variable}/"):
            path = (run_dir / value.removeprefix(f"{variable}/")).resolve()
            if not path.is_relative_to(run_dir.parent.resolve()):
                return "missing", "points outside the knowledge run bundles"
            return ("ok", "saved in a run bundle") if path.is_file() else ("missing", f"not in the run bundle: {path.name}")
    relative = value
    for pattern in CHECKOUT_PATTERNS:
        match = pattern.match(value)
        if match:
            relative = match.group("rel")
            break
    if Path(relative).is_absolute():
        return "missing", "outside the repository and the run bundles"
    if kind == "pythonpath" and relative.rstrip("/") in ("", "."):
        return "ok", "repository root"
    return _in_repository(root, commit, patched, relative.rstrip("/"))


def _native_imports(root: Path, run_dir: Path, commit: str, patched: set[str],
                    repro: str) -> dict[str, tuple[str, str]]:
    """Accept native inputs only with an executable, source-pinned rebuild path.

    The binary inventory records observed bytes; CI verifies the recipe and
    declarations without importing or rebuilding GPU code.
    """
    manifest = run_dir / "native-imports.json"
    if not manifest.exists():
        return {}
    if manifest.is_symlink():
        raise ValueError("Native import manifest must be a regular bundle file")
    document = json.loads(manifest.read_text())
    if (not isinstance(document, dict) or set(document) != {"version", "imports"}
            or type(document["version"]) is not int or document["version"] != 1
            or not isinstance(document["imports"], list) or not document["imports"]):
        raise ValueError("Invalid native import manifest")
    preparation = repro.split(COMMAND_MARKER, 1)[0]
    calls = [shlex.split(line, comments=True) for line in preparation.splitlines()]
    result: dict[str, tuple[str, str]] = {}
    for entry in document["imports"]:
        if not isinstance(entry, dict) or set(entry) != {"directory", "rebuild", "files"}:
            raise ValueError("Native import needs directory, rebuild and files")
        directory, script, files = entry["directory"], entry["rebuild"], entry["files"]
        if (not isinstance(directory, str) or not Path(directory).is_absolute() or ".." in Path(directory).parts
                or directory.rstrip("/") in result):
            raise ValueError("Native import directories must be explicit and unique")
        if not isinstance(script, str) or Path(script).name != script or not script.endswith(".sh"):
            raise ValueError("Native rebuild must name a bundled shell script")
        recipe = run_dir / script
        if recipe.is_symlink() or not recipe.is_file():
            raise ValueError("Native rebuild script is missing from the bundle")
        if not any(call in (["bash", f"$SCRIPT_DIR/{script}"], ["bash", f"${{SCRIPT_DIR}}/{script}"]) for call in calls):
            raise ValueError("repro.sh must call the native rebuild before its original command")
        if not isinstance(files, dict) or not files:
            raise ValueError("Native import needs a binary inventory")
        for name, record in files.items():
            if (not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*\.so", name)
                    or not isinstance(record, dict) or set(record) != {"sha256", "bytes"}
                    or not isinstance(record["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
                    or type(record["bytes"]) is not int or record["bytes"] <= 0):
                raise ValueError("Native inventory must contain only hashed shared libraries")
        references = _references(recipe.read_text())
        if not references or any(kind == "pythonpath" for kind, _ in references):
            raise ValueError("Native rebuild needs source references without another external PYTHONPATH")
        statuses = [_resolve(root, run_dir, commit, patched, kind, value) for kind, value in references]
        if any(status == "missing" for status, _ in statuses):
            raise ValueError("Native rebuild references unavailable source")
        result[directory.rstrip("/")] = next((s for s in statuses if s[0] != "ok"),
            ("ok", "native inventory with a source-pinned rebuild called by repro.sh"))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print every finding as JSON")
    parser.add_argument("--strict", action="store_true", help="Also fail on references at commits absent from this clone")
    args = parser.parse_args()
    root = repo_root()
    runs = Path(os.environ.get("KNOWLEDGE_DIR") or root / "knowledge") / "runs"
    repros = sorted(runs.glob("*/repro.sh"))
    findings = [f for repro in repros for f in check_run(root, repro)]
    if args.json:
        print(json.dumps([asdict(f) for f in findings], ensure_ascii=False, indent=2))
    missing = [f for f in findings if f.status == "missing"]
    unverifiable = [f for f in findings if f.status == "unverifiable"]
    for f in missing:
        print(f"ERROR: {f.run}: {f.kind} {f.reference} ({f.detail})")
    for f in unverifiable:
        print(f"WARN: {f.run}: {f.kind} {f.reference} ({f.detail})")
    print(f"\n{len(repros)} repro.sh, {len(findings)} script references — {len(missing)} missing, {len(unverifiable)} unverifiable.")
    return 1 if missing or (args.strict and unverifiable) else 0


if __name__ == "__main__":
    raise SystemExit(main())

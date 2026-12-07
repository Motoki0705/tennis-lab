"""Select and run repository convention tests for a local change before push."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

from .lanes import SHARED_FILES, load_registry
from .runner import test_environment

ROOT = Path(__file__).resolve().parents[2]
LANE_SUITES = (
    "agents-documentation",
    "configuration-audit",
    "geometry-documentation",
    "github-automation",
    "github-labels",
    "precommit-wrapper",
    "public-documentation",
)
ARCHITECTURE_FILE = "tests/e2e/development/test_architecture_boundaries.py"
CI_LANES_FILE = "tests/e2e/development/test_ci_test_lanes.py"
SHARED_TEST_PATHS = (
    *sorted(SHARED_FILES),
    "pytest.ini",
    ".pytest.ini",
    "tox.ini",
    "conftest.py",
    "**/conftest.py",
    "tests/support/**",
)


@dataclass(frozen=True)
class Rule:
    tests: tuple[str, ...]
    paths: tuple[str, ...]


LOCAL_RULES = {
    "architecture-consumers": Rule(
        (
            f"{ARCHITECTURE_FILE}::test_removed_modules_have_no_forwarding_path_or_owned_reference",
            f"{ARCHITECTURE_FILE}::test_static_src_import_modules_exist",
            f"{ARCHITECTURE_FILE}::test_tennis_scene_configuration_consumers_import_from_domain_modules",
            f"{ARCHITECTURE_FILE}::test_repository_cli_and_dynamic_target_modules_exist",
        ),
        (
            "scripts/**",
            ".spin/**",
            "experiments/**",
            "tests/*.py",
            "tests/benchmarks/**",
        ),
    ),
    "configuration-source-contracts": Rule(
        (
            "tests/unit/utils/configuration/test_audit.py",
            "tests/unit/utils/configuration/test_contracts.py",
        ),
        ("src/**",),
    ),
    "knowledge-reproduction": Rule(
        (
            "tests/e2e/skills/test_knowledge_repro_paths.py::test_the_repository_bundles_reference_only_reproducible_scripts",
        ),
        ("knowledge/runs/**", ".agents/skills/knowledge-control/scripts/**"),
    ),
    "ci-workflow": Rule(
        (
            f"{CI_LANES_FILE}::test_ci_is_manual_dispatch_only_and_labeler_ignores_logs",
            f"{CI_LANES_FILE}::test_actions_parallelize_lint_and_cpu_shards_and_always_aggregate",
        ),
        (".github/workflows/**", "scripts/ci_metrics/**"),
    ),
    "progression-state-compatibility": Rule(
        (
            "tests/e2e/agents_ops/test_runtime_generation.py::test_saved_target_stages_remain_readable",
        ),
        (".agents/ops/review/progression.py", ".agents/ops/runtime/state_contract.py"),
    ),
    "shared-memory-ci-scope": Rule(
        (
            f"{CI_LANES_FILE}::test_shared_memory_ci_scope_checks_exact_filenames_and_the_event_diff",
        ),
        (
            ".github/workflows/ci.yml",
            ".agents/ops/shared_memory/**",
            ".agents/ops/lib/git_environment.py",
            ".agents/ops/runtime/**",
        ),
    ),
}


def _match(paths: list[str], patterns: tuple[str, ...]) -> str | None:
    return next(
        (
            f"{path!r} matches {pattern!r}"
            for path in paths
            for pattern in patterns
            if fnmatchcase(path, pattern)
        ),
        None,
    )


def select_tests(root: Path, paths: list[str]) -> tuple[list[str], list[str]]:
    registry, files = load_registry(root)
    lanes = {suite["id"]: suite for suite in registry["suites"]}
    rules = {
        name: Rule(tuple(lanes[name]["files"]), tuple(lanes[name]["paths"]))
        for name in LANE_SUITES
    }
    # Ordinary PRs defer this suite. Source/dependency changes request the full
    # sweep locally, and external consumer changes request the reference checks.
    name = "architecture-boundaries"
    rules[name] = Rule(
        tuple(lanes[name]["files"]), ("src/**", "third_party/**", ".gitmodules")
    )
    rules["documented-preflight"] = Rule(
        (
            "tests/e2e/tennis_scene/test_preflight_cli.py::test_documented_preflight_exits_zero_when_assets_are_ready",
        ),
        (*lanes["scene-cli"]["paths"], ".gitmodules"),
    )
    rules.update(LOCAL_RULES)

    known_files = set(files)
    paths = sorted(set(paths))
    shared = _match(paths, SHARED_TEST_PATHS)
    selected: list[str] = []
    reasons: list[str] = []
    for name, rule in sorted(rules.items()):
        test_files = tuple(node.split("::", 1)[0] for node in rule.tests)
        if missing := set(test_files) - known_files:
            raise ValueError(f"{name} references missing test files {sorted(missing)}")
        match = shared or _match(paths, (*test_files, *rule.paths))
        if match is None:
            reasons.append(f"skip {name} (no matching change)")
            continue
        reasons.append(f"run {name} ({match})")
        reasons.extend(f"  {node}" for node in rule.tests)
        selected.extend(rule.tests)
    distinct = dict.fromkeys(selected)
    return [
        node
        for node in distinct
        if "::" not in node or node.split("::", 1)[0] not in distinct
    ], reasons


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, check=True, timeout=15
    ).stdout


def _revision(root: Path, ref: str) -> str:
    return (
        _git(root, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
        .decode()
        .strip()
    )


def changed_paths(root: Path, base: str, head: str) -> list[str]:
    raw = _git(
        root,
        "diff",
        "--no-renames",  # Include both sides of a rename in name-only output.
        "--ignore-submodules=none",  # Include committed gitlink updates regardless of Git config.
        "--name-only",
        "-z",
        f"{base}...{head}",
        "--",
    )
    return os.fsdecode(raw).split("\0")[:-1]


def _relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or ".." in path.parts:
        raise argparse.ArgumentTypeError(
            f"expected a repository-relative path, got {value!r}"
        )
    return path.as_posix()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        help="compare the committed diff against this ref (default origin/main)",
    )
    parser.add_argument(
        "--list", action="store_true", help="show the selection without running pytest"
    )
    parser.add_argument(
        "--no-resource-wait",
        action="store_true",
        help="return 75 if foreground resources are busy before starting pytest",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=_relative_path,
        help="explicit repository-relative changed paths",
    )
    args = parser.parse_args(argv)
    if args.base is not None and args.paths:
        parser.error("use --base or explicit paths")

    try:
        head = _revision(ROOT, "HEAD")
        paths = args.paths
        if paths:
            source = f"explicit paths {sorted(set(paths))!r}"
        else:
            base = _revision(
                ROOT, args.base if args.base is not None else "origin/main"
            )
            paths = changed_paths(ROOT, base, head)
            source = f"git diff {base}...{head} ({len(paths)} paths)"
        selected, reasons = select_tests(ROOT, paths)
    except subprocess.CalledProcessError as exc:
        detail = os.fsdecode(exc.stderr).strip()
        parser.error(f"cannot determine changed paths ({exc})\n{detail}")
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError) as exc:
        parser.error(f"cannot select pre-push tests ({exc})")

    print(f"Pre-push tests for HEAD {head}\n{source}")
    print("\n".join(reasons), flush=True)
    if not selected:
        print("No pre-push tests matched the changed paths.")
        return 0
    if args.list:
        print("Selection preview. Run without --list to execute pytest.")
        return 0

    started = time.monotonic()
    environment = test_environment(dict(os.environ))
    # The wrapper reuses a local job's reservation via the inherited lease FD.
    lease_fd = environment.get("TL_LOCAL_RESOURCE_LEASE_FD")
    resource_options = ["--no-resource-wait"] if args.no_resource_wait else []
    try:
        result = subprocess.run(
            [
                "bash",
                str(ROOT / ".agents/ops/pytest_locked.sh"),
                *resource_options,
                "-q",
                "-ra",
                "-n",
                "0",
                "--no-cov",
                *selected,
            ],
            cwd=ROOT,
            env=environment,
            pass_fds=(int(lease_fd),) if lease_fd is not None else (),
            check=False,
        )
    except (OSError, ValueError) as exc:
        parser.error(f"cannot start pre-push pytest ({exc})")
    code = result.returncode if result.returncode >= 0 else 128 - result.returncode
    if args.no_resource_wait and code == os.EX_TEMPFAIL:
        if lease_fd is None:
            print("Pre-push pytest did not start because local resources are busy.")
            return code
        print("Pre-push pytest returned 75 despite an inherited resource lease.")
        code = 1
    print(
        f"Pre-push pytest exited {code} in {time.monotonic() - started:.2f}s",
        flush=True,
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())

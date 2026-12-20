"""Guard local convention dependencies and the integrity of saved shard plans."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from scripts.ci_metrics.lanes import (
    digest,
    load_registry,
    make_plan,
    validate_plan,
    validate_registry,
)
from scripts.ci_metrics.prepush import select_tests

ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        ("AGENTS.md", "tests/e2e/agents_ops/test_agents_docs.py"),
        ("src/example.py", "tests/e2e/development/test_architecture_boundaries.py"),
        (
            "scripts/audit_configuration.py",
            "tests/e2e/development/test_configuration_audit.py",
        ),
        (".pre-commit-config.yaml", "tests/e2e/development/test_precommit.py"),
        (
            ".github/ISSUE_TEMPLATE/04_research_theme.md",
            "tests/e2e/development/test_sync_github_labels.py",
        ),
        ("LICENSES.zh-CN.md", "tests/e2e/development/test_license_documents.py"),
        (
            "assets/branding/tennis-lab-header.png",
            "tests/e2e/development/test_readme_layout.py",
        ),
        (
            "src/tasks/plcs/README.md",
            "tests/e2e/development/test_reference_camera_documentation.py",
        ),
        (
            "src/tasks/blcs/README.md",
            "tests/integration/tasks/test_court_keypoint_contract_documentation.py",
        ),
        (
            ".github/dependabot.yml",
            "tests/integration/github/test_automation_config.py",
        ),
    ],
)
def test_local_convention_tests_are_selected_by_dependency(
    changed: str, expected: str
) -> None:
    selected, _ = select_tests(ROOT, [changed])
    assert expected in selected


def test_own_files_and_shared_changes_cover_registered_groups() -> None:
    registry, _ = load_registry(ROOT)
    shared, _ = select_tests(ROOT, ["tests/conftest.py"])
    for suite in registry["suites"]:
        for filename in suite["files"]:
            selected, _ = select_tests(ROOT, [filename])
            assert set(suite["files"]) <= set(selected) & set(shared)


@pytest.fixture
def lane_registry() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "suites": [
            {
                "id": "wide",
                "files": ["tests/test_wide.py"],
                "paths": ["tools/wide/**", "tests/wide/**"],
                "reason": "Independent broad runner regression",
                "owner": "repository-owner",
            }
        ],
    }


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate_file",
        "duplicate_id",
        "missing_file",
        "glob_file",
        "missing_reason",
        "blank_reason",
        "missing_owner",
        "blank_owner",
        "non_list_paths",
        "absolute_path",
        "parent_path",
        "unknown_field",
    ],
)
def test_lane_registry_rejects_invalid_exceptions(
    lane_registry: dict[str, Any], fault: str
) -> None:
    import copy

    suite = lane_registry["suites"][0]
    if fault in {"duplicate_file", "duplicate_id"}:
        extra = copy.deepcopy(suite)
        if fault == "duplicate_file":
            extra["id"] = "second"
        lane_registry["suites"].append(extra)
    elif fault in {"missing_file", "glob_file"}:
        suite["files"] = [
            "tests/missing.py" if fault == "missing_file" else "tests/test_*.py"
        ]
    elif fault.startswith("missing_"):
        del suite[fault.removeprefix("missing_")]
    elif fault.startswith("blank_"):
        suite[fault.removeprefix("blank_")] = "  "
    elif fault == "non_list_paths":
        suite["paths"] = None
    elif fault == "absolute_path":
        suite["paths"] = ["/tools/**"]
    elif fault == "parent_path":
        suite["paths"] = ["tools/../**"]
    else:
        suite["weekly"] = True
    with pytest.raises(ValueError):
        validate_registry(lane_registry, ["tests/test_wide.py"])


def test_invalid_or_stale_plan_cannot_silently_defer_tests(
    lane_registry: dict[str, Any],
) -> None:
    plan = make_plan(
        lane_registry,
        ["tests/test_wide.py"],
        source_sha="head",
        event="pull_request",
        base_sha="base",
        head_sha="head",
    )
    plan["requested_suites"] = ["wide"]
    with pytest.raises(ValueError, match="identity"):
        validate_plan(plan)

    plan["plan_id"] = digest({k: v for k, v in plan.items() if k != "plan_id"})
    with pytest.raises(ValueError, match="registry/diff"):
        validate_plan(plan)

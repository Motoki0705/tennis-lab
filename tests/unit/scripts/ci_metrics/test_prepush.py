"""Local pre-push selection covers recorded CI regressions and preserves failure."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from scripts.ci_metrics import prepush

ROOT = Path(__file__).resolve().parents[4]
ARCHITECTURE = "tests/e2e/development/test_architecture_boundaries.py"


@pytest.mark.parametrize(
    ("changed", "failed_nodes"),
    [
        # PR #2851, CI run 46226551162. Exercise specific changed paths from
        # the PR to keep unrelated shared changes from masking a coverage gap.
        pytest.param(
            "src/tennis_scene/installation.py",
            (
                f"{ARCHITECTURE}::test_library_main_guards_are_absent",
                "tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit",
                "tests/unit/utils/configuration/test_contracts.py::test_all_inventoried_runtime_boundaries_expose_truthful_authorities",
            ),
            id="pr2851-source",
        ),
        pytest.param(
            "docs/installation/README.ja.md",
            (
                "tests/e2e/tennis_scene/test_preflight_cli.py::test_documented_preflight_exits_zero_when_assets_are_ready",
            ),
            id="pr2851-documented-command",
        ),
        pytest.param(
            "src/tasks/player_association/appearance/encoders.py",
            (
                "tests/e2e/tennis_scene/test_preflight_cli.py::test_documented_preflight_exits_zero_when_assets_are_ready",
            ),
            id="preflight-encoder-weights",
        ),
        pytest.param(
            ".agents/ops/runtime/verify.py",
            (
                "tests/e2e/agents_ops/test_runtime_generation.py::test_verifier_exit_contract",
            ),
            id="runtime-verification",
        ),
        # PR #2874, PR run 46233473890 and main run 46377728472.
        pytest.param(
            "knowledge/runs/run-meiji-heading-reference/repro.sh",
            (
                "tests/e2e/skills/test_knowledge_repro_paths.py::test_the_repository_bundles_reference_only_reproducible_scripts",
            ),
            id="pr2874-reproduction",
        ),
        pytest.param(
            "src/tennis_scene/pipeline/components/body/reconstruction.py",
            (f"{ARCHITECTURE}::test_tennis_scene_does_not_reexport_imported_symbols",),
            id="tennis-scene-reexport",
        ),
    ],
)
def test_recorded_regressions_are_selected_for_their_changed_path(
    changed: str, failed_nodes: tuple[str, ...]
) -> None:
    selected, reasons = prepush.select_tests(ROOT, [changed])
    for node in failed_nodes:
        assert node in selected or node.split("::", 1)[0] in selected
    assert any(changed in reason for reason in reasons if reason.startswith("run "))


@pytest.mark.parametrize(
    ("path", "workflows"),
    [
        (
            ".github/workflows/ci.yml",
            {"test_ci_test_lanes.py", "test_prepush_git.py", "test_knowledge_ci.py"},
        ),
        (
            ".github/workflows/knowledge.yml",
            {"test_ci_test_lanes.py", "test_prepush_git.py", "test_knowledge_ci.py"},
        ),
        (".agents/ops/lib/knowledge_ci.py", {"test_knowledge_ci.py"}),
        (".spin/cmds.py", {"test_ci_test_lanes.py", "test_prepush_git.py"}),
        (
            "scripts/ci_metrics/unit_plugin.py",
            {"test_ci_test_lanes.py", "test_prepush_git.py"},
        ),
        ("docs/installation/README.ja.md", set()),
    ],
)
def test_prepush_checks_current_workflows_by_file(
    path: str, workflows: set[str]
) -> None:
    selected, _ = prepush.select_tests(ROOT, [path])
    targets = {"test_ci_test_lanes.py", "test_prepush_git.py", "test_knowledge_ci.py"}
    assert {
        Path(node).name
        for node in selected
        if Path(node.split("::")[0]).name in targets
    } == workflows


def test_local_rule_name_cannot_hide_a_registered_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(prepush.LOCAL_RULES, "github-labels", prepush.Rule((), ()))
    with pytest.raises(ValueError, match="duplicate pre-push rules.*github-labels"):
        prepush.select_tests(ROOT, [".github/labels.yml"])


def test_unrelated_changes_do_not_request_unscoped_tests() -> None:
    selected, reasons = prepush.select_tests(ROOT, ["assets/demonstration.webm"])

    # This can affect public documentation. An unrelated media file has no
    # effect on the architecture snapshot or configuration audit.
    assert "tests/e2e/development/test_readme_layout.py" in selected
    assert ARCHITECTURE not in selected
    assert "tests/unit/utils/configuration/test_audit.py" not in selected
    assert "skip architecture-boundaries (no matching change)" in reasons


def test_consumer_checks_are_covered_once_when_a_source_file_also_changes() -> None:
    script = "scripts/audit_configuration.py"
    node = f"{ARCHITECTURE}::test_repository_cli_and_dynamic_target_modules_exist"

    selected, _ = prepush.select_tests(ROOT, [script])
    assert node in selected and ARCHITECTURE not in selected

    selected, _ = prepush.select_tests(
        ROOT, [script, "src/utils/configuration/audit.py"]
    )
    assert [target for target in selected if target.startswith(ARCHITECTURE)] == [
        ARCHITECTURE
    ]


@pytest.mark.parametrize(
    ("lease_fd", "resource_options", "child_status"),
    [
        (None, [], 1),
        (None, ["--no-resource-wait"], 1),
        (9, [], 1),
        (9, ["--no-resource-wait"], 75),
    ],
    ids=[
        "foreground",
        "foreground-if-available",
        "local-job",
        "local-job-if-available",
    ],
)
def test_cli_propagates_pytest_failure_with_the_selected_target(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    lease_fd: int | None,
    resource_options: list[str],
    child_status: int,
) -> None:
    monkeypatch.setattr(prepush, "_revision", lambda root, ref: "a" * 40)
    target = "tests/e2e/development/test_precommit.py"
    if lease_fd is None:
        monkeypatch.delenv("TL_LOCAL_RESOURCE_LEASE_FD", raising=False)
    else:
        monkeypatch.setenv("TL_LOCAL_RESOURCE_LEASE_FD", str(lease_fd))

    def run_with_pytest_failure(
        command: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[bytes]:
        assert command == [
            "bash",
            str(ROOT / ".agents/ops/pytest_locked.sh"),
            *resource_options,
            "-q",
            "-ra",
            "-n",
            "0",
            "--no-cov",
            target,
        ]
        assert kwargs["cwd"] == ROOT
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert kwargs["pass_fds"] == (() if lease_fd is None else (lease_fd,))
        assert kwargs["env"].get("TL_LOCAL_RESOURCE_LEASE_FD") == (
            None if lease_fd is None else str(lease_fd)
        )
        return subprocess.CompletedProcess(command, child_status)

    monkeypatch.setattr(prepush.subprocess, "run", run_with_pytest_failure)

    assert prepush.main([*resource_options, ".pre-commit-config.yaml"]) == 1
    output = capsys.readouterr().out
    assert "run precommit-wrapper" in output and target in output
    assert "Pre-push pytest exited 1" in output


def test_diff_parses_nul_delimited_names_without_splitting_newlines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def diff(root: Path, *args: str) -> bytes:
        assert args[0] == "diff" and "-z" in args and "--no-renames" in args
        assert "base...head" in args
        return b"before\nrename.py\x00after rename.py\x00"

    monkeypatch.setattr(prepush, "_git", diff)
    assert prepush.changed_paths(ROOT, "base", "head") == [
        "before\nrename.py",
        "after rename.py",
    ]

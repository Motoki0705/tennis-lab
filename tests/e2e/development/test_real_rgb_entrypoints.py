"""Retired real-RGB root scripts stay removed and production src never imports root scripts."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
REMOVED_ENTRYPOINTS = (
    "src/tasks/blcs/scripts/evaluate_real.py",
    "scripts/analysis/benchmark_vitpose_precision.py",
    "scripts/analysis/calibrate_slcs_ball_velocity.py",
    "scripts/analysis/compare_slcs_ball_anchors.py",
    "scripts/analysis/compare_slcs_ball_transitions.py",
    "scripts/analysis/compare_slcs_conditions.py",
    "scripts/analysis/evaluate_blcs_real.py",
    "scripts/analysis/evaluate_refinement.py",
    "scripts/analysis/evaluate_slcs_run.py",
    "scripts/analysis/import_broadcast_ball.py",
    "scripts/analysis/meiji_court_probe.py",
    "scripts/analysis/meiji_court_probe.yaml",
    "scripts/analysis/prepare_blcs_real_dataset.py",
    "scripts/analysis/prepare_plcs_motion_split.py",
    "scripts/analysis/prepare_plcs_subset.py",
    "scripts/analysis/render_reconstruction_review.py",
    "scripts/analysis/report_slcs_validation.py",
    "scripts/datasets/build_real_rgb.sh",
    "scripts/visualization/README.md",
    "scripts/visualization/slcs_pr_clip.py",
)


def test_removed_real_rgb_entrypoints_have_no_root_shims() -> None:
    assert not [name for name in REMOVED_ENTRYPOINTS if (REPO_ROOT / name).exists()]
    # Existing, unrelated operational tooling is outside this migration.
    for name in (
        "scripts/audit_configuration.py",
        "scripts/run_in_repo_venv.sh",
    ):
        assert (REPO_ROOT / name).is_file(), name


def test_production_code_has_no_reverse_imports_from_root_scripts() -> None:
    # Pytest's configured test paths under src (src/tennis_web/tests) are tests
    # of root scripts as well as of src, so they are not production code.
    settings = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    test_roots = [REPO_ROOT / name for name in settings["tool"]["pytest"]["ini_options"]["testpaths"]]
    assert REPO_ROOT / "src/tennis_web/tests" in test_roots
    offenders: list[str] = []
    for path in sorted((REPO_ROOT / "src").rglob("*.py")):
        if any(path.is_relative_to(root) for root in test_roots):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                modules = [node.module]
            else:
                continue
            if any(
                name == "scripts" or name.startswith("scripts.") for name in modules
            ):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert not offenders, offenders

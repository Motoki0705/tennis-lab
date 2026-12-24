"""Explicit asset acceptance cannot be green when a test did not execute."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "source,expected",
    [
        ("def test_ok(): pass", 0),
        ("import pytest\ndef test_skip(): pytest.skip('no asset')", 1),
        ("import pytest\npytest.skip('no asset', allow_module_level=True)", 1),
        ("def helper(): pass", 1),
    ],
)
def test_required_execution_reports_missing_acceptance(
    tmp_path: Path, source: str, expected: int
) -> None:
    path = tmp_path / "test_acceptance.py"
    path.write_text(source)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "-p",
            "scripts.ci_metrics.require_execution",
            str(path),
        ],
        env={**os.environ, "PYTHONPATH": str(ROOT), "PYTEST_ADDOPTS": ""},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == expected, completed.stdout + completed.stderr


@pytest.mark.parametrize("workers", [0, 2])
def test_missing_call_is_detected_even_with_an_equal_number_of_reports(
    tmp_path: Path, workers: int
) -> None:
    (tmp_path / "test_pair.py").write_text(
        "def test_first(): pass\ndef test_second(): pass\n"
    )
    (tmp_path / "conftest.py").write_text(
        "import pytest\n"
        "def pytest_configure(config):\n"
        "    global worker\n"
        "    worker = hasattr(config, 'workerinput')\n"
        "@pytest.hookimpl(tryfirst=True)\n"
        "def pytest_runtest_logreport(report):\n"
        "    if not worker and report.when == 'call':\n"
        "        report.nodeid = report.nodeid.replace('test_second', 'test_first')\n"
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-n", str(workers), "-p",
         "scripts.ci_metrics.require_execution", "test_pair.py"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT), "PYTEST_ADDOPTS": ""},
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "MISSING CALL: test_pair.py::test_second" in output
    assert "EXTRA CALL: test_pair.py::test_first" in output, output


def test_unit_checkout_override_ends_before_real_git_discovery(tmp_path: Path) -> None:
    """Run both layers in order in one interpreter, using the real Unit fixture."""
    unit = tmp_path / "unit"
    integration = tmp_path / "integration"
    unit.mkdir()
    integration.mkdir()
    (unit / "conftest.py").write_bytes((ROOT / "tests/unit/conftest.py").read_bytes())
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "nested").mkdir()
    prefix = (
        "from pathlib import Path\n"
        "from src.utils.configuration import local_storage\n"
        "repo = Path(__file__).parents[1] / 'repo'\n"
        "checkout = repo / 'nested'\n"
    )
    (unit / "test_override.py").write_text(
        prefix + "def test_unit(): assert local_storage._standard_repository(checkout) == checkout\n"
    )
    (integration / "test_discovery.py").write_text(
        prefix + "def test_git(): assert local_storage._standard_repository(checkout) == repo\n"
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-n", "0", "unit", "integration"],
        env={**os.environ, "PYTHONPATH": str(ROOT), "PYTEST_ADDOPTS": ""},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout

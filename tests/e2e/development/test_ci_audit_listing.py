"""The weekly audit lists the same excluded node IDs whatever the default verbosity is."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.ci_metrics.audit_summary import ListingError, read_excluded

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = ROOT / ".github/workflows/integration-e2e-audit.yml"
MARKED = """import pytest

def test_plain():
    pass

@pytest.mark.local_data
def test_assets():
    pass

@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.cuda)])
def test_device(device):
    pass
"""


def _listing() -> tuple[str, list[str]]:
    """The workflow's marker expression and the options of its listing command."""
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = {step["name"]: step for step in workflow["jobs"]["audit"]["steps"]}
    command = steps["List the tests excluded by marker"]["run"].replace("\\\n", " ")
    options = shlex.split(command.split("-m pytest", 1)[1].split(">", 1)[0])
    return workflow["env"]["EXCLUDED_MARKERS"], options


def _collect(tmp_path: Path, source: str, addopts: str, options: list[str]) -> Path:
    markers, _ = _listing()
    suite = tmp_path / "suite"
    suite.mkdir(exist_ok=True)
    (suite / "test_sample.py").write_text(source, encoding="utf-8")
    substitutions = {"$excluded": [markers], "${paths[@]}": ["suite"]}
    arguments = [value for option in options for value in substitutions.get(option, [option])]
    completed = subprocess.run(
        # The repository's ini supplies the same addopts (--verbose, -n auto) as in the workflow.
        [sys.executable, "-m", "pytest", "-c", str(ROOT / "pyproject.toml"), "--rootdir", str(tmp_path), *arguments],
        cwd=tmp_path, env={**os.environ, "PYTEST_ADDOPTS": addopts},
        capture_output=True, text=True, timeout=120, check=False,
    )
    # The workflow accepts 0, and 5 when no test carries an excluded marker.
    assert completed.returncode in (0, 5), completed.stdout + completed.stderr
    listing = tmp_path / "excluded.txt"
    listing.write_text(completed.stdout, encoding="utf-8")
    return listing


@pytest.mark.parametrize("addopts", ["", "-q", "-qq", "-v", "-vv"])
def test_listing_reads_node_ids_at_any_default_verbosity(tmp_path: Path, addopts: str) -> None:
    _, options = _listing()
    assert read_excluded(_collect(tmp_path, MARKED, addopts, options)) == [
        "suite/test_sample.py::test_assets", "suite/test_sample.py::test_device[gpu]",
    ]


def test_a_shard_without_marked_tests_lists_zero(tmp_path: Path) -> None:
    _, options = _listing()
    assert read_excluded(_collect(tmp_path, "def test_plain():\n    pass\n", "", options)) == []


def test_relying_on_the_default_verbosity_is_detected_instead_of_reading_zero(tmp_path: Path) -> None:
    # The previous command combined -qq with addopts' --verbose. One more -q prints
    # file counts and no summary line.
    _, options = _listing()
    previous = ["-qq" if option == "--verbosity=-1" else option for option in options]
    with pytest.raises(ListingError, match="not pytest's collection summary"):
        read_excluded(_collect(tmp_path, MARKED, "-q", previous))

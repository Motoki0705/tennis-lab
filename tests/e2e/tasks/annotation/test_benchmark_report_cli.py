from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tests.support.annotation_benchmarks import Fixture


def test_cli_report_is_immutable_and_schema_is_available(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path / "annotation")
    command = [
        sys.executable,
        "-m",
        "src.tasks.annotation",
        "benchmark-report",
        "--operation",
        str(fixture.layout.artifact_path(fixture.comparison)),
        "--sha256",
        fixture.comparison.digest,
        "--test-root",
        str(fixture.layout.root),
    ]
    first = subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
    second = subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
    assert json.loads(first.stdout) == json.loads(second.stdout)
    schema = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.tasks.annotation",
            "schema",
            "--type",
            "benchmark_condition",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert json.loads(schema.stdout)["title"] == "ConditionSpec"

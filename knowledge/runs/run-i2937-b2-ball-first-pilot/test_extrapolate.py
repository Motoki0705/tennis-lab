"""The stored pilot scales the measured stages and gates the projected range."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


def test_extrapolation_separates_people_body_and_cpu_preprocessing(tmp_path: Path) -> None:
    bundle = Path(__file__).parent
    ball_log = tmp_path / "time-ball.txt"
    ball_log.write_text("Elapsed (wall clock) time (h:mm:ss or m:ss): 20:17.89\n")
    output = tmp_path / "extrapolation.json"
    subprocess.run(
        [
            sys.executable, str(bundle / "extrapolate.py"),
            "--export", str(bundle / "export.json"),
            "--ball-log", str(ball_log),
            "--windows", str(bundle / "windows.json"),
            "--reference", str(bundle / "reference.json"),
            "--output", str(output),
        ],
        check=True,
    )
    report = json.loads(output.read_text())
    linear = report["extrapolation"]["linear"]
    assert linear["hours"]["ball"] == pytest.approx(2.19560, abs=0.00001)
    # Lower uses DINO + ViTPose. Upper adds the separate appearance model.
    assert linear["hours"]["ball_and_people"] == pytest.approx([19.29745, 20.00522], abs=0.00001)
    assert linear["hours"]["body"] == pytest.approx([2.01926, 2.53460], abs=0.00001)
    # CPU stages are reported separately from the GPU reservations.
    assert linear["cpu_hours"]["candidates"][0] == pytest.approx(0.20520, abs=0.00003)
    assert linear["cpu_hours"]["player_slots"][1] == pytest.approx(0.07585, abs=0.00003)
    assert report["gpu_gate"]["linear"]["ball_and_people"] == "within_limit"
    assert report["gpu_gate"]["linear"]["body"] == "over_limit"
    assert report["launch_ready"] is False

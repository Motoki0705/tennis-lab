import subprocess
import sys
from pathlib import Path


def test_missing_budget_has_no_training_default(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.tasks.ball_detection.scripts.train",
            "--stage",
            "temporal",
            "--architecture",
            "dpt",
            "--phase",
            "pretrain",
            "--output",
            str(tmp_path / "run"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (
        result.returncode != 0
        and "--updates" in result.stderr
        and "--warmup-updates" in result.stderr
    )
    assert not (tmp_path / "run").exists()

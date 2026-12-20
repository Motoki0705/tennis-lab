from __future__ import annotations

import os
import subprocess
from pathlib import Path

_LAUNCHER_4451 = Path("src/tasks/event_vlm/rl/meiji_ia_4451.sh")


def test_launcher_rejects_an_explicit_empty_resume_uri_before_any_work(
    tmp_path: Path,
) -> None:
    def launch(name: str, *args: str) -> tuple[subprocess.CompletedProcess[str], Path]:
        output = tmp_path / name
        output.mkdir()
        env = {
            **os.environ,
            # Nothing exists under /hpc_share/$USER, so preparation fails after it starts.
            "USER": "fixture-user",
            "LSB_JOBID": "1",
            "TENNIS_MEIJI_IA_ROOT": str(tmp_path / "root"),
            "TENNIS_MEIJI_IA_INPUT_DIR": str(tmp_path / "inputs"),
            "TENNIS_MEIJI_IA_OUTPUT_DIR": str(output),
            "TENNIS_MEIJI_IA_DRIVE_OUTPUTS": "drive:fixture/outputs",
        }
        result = subprocess.run(
            ["bash", str(_LAUNCHER_4451), *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return result, output

    for mode in ("pilot", "train"):
        result, output = launch(f"empty-{mode}", mode, "")
        assert result.returncode == 2
        assert "previous Drive output URI is empty" in result.stderr
        assert not any(output.iterdir())

    # A new run and a resume both pass the argument check and start preparing.
    for name, args in (("new", ("train",)), ("resume", ("train", "drive:old/run"))):
        result, output = launch(name, *args)
        assert result.returncode != 2, result.stderr
        assert (output / "inputs.json").is_file()

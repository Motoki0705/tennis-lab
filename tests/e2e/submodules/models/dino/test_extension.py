import subprocess
from pathlib import Path

from src.utils.paths import PROJECT_ROOT


def test_build_rejects_existing_binary_before_build(tmp_path: Path) -> None:
    output = tmp_path / "output"
    (output / "lib").mkdir(parents=True)
    (output / "lib/MultiScaleDeformableAttention.so").touch()
    result = subprocess.run(
        ["bash", str(PROJECT_ROOT / "scripts/build_dino_extension.sh"), str(tmp_path), str(output)],
        cwd=PROJECT_ROOT, capture_output=True, text=True, check=False, timeout=120,
    )
    assert result.returncode == 1
    assert "already exists" in result.stderr
    assert not (output / "build.json").exists()

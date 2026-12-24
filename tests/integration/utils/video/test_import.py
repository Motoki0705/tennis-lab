import subprocess
import sys

from src.utils.paths import PROJECT_ROOT


def test_exporting_a_clip_does_not_wait_for_torch() -> None:
    """Every clip is encoded in a new process, and loading torch takes seconds."""
    program = (
        "import sys, src.tennis_scene.human_annotation.web.exporting\n"
        "sys.exit('torch' in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", program], check=True, cwd=PROJECT_ROOT)

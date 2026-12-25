"""Launch a checkout's test module in a fresh Python interpreter."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_RUN_MODULE = """
import runpy
import sys
from pathlib import Path
from types import ModuleType

package = ModuleType("tests")
package.__path__ = [str(Path.cwd() / "tests")]
sys.modules["tests"] = package
runpy.run_module(sys.argv.pop(1), run_name="__main__", alter_sys=True)
"""


def isolated_module_command(module: str, *arguments: str) -> list[str]:
    """Run from the repo root so installed packages named tests cannot shadow it."""
    return [sys.executable, "-c", _RUN_MODULE, module, *arguments]


def assert_module_succeeds(module_file: str, *arguments: str, cwd: Path) -> None:
    """Run a checkout's module with bytecode writes disabled."""
    module_path = Path(module_file).resolve().relative_to(cwd).with_suffix("")
    result = subprocess.run(
        [sys.executable, "-B", "-m", ".".join(module_path.parts), *arguments],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr

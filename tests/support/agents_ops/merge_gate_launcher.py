"""Inject the direct controller entry for progression tests using fake GitHub.

Production starts the controller as a systemd service through ``tl``. Tests
start the same ``merge-gate`` entry through the test ``tl`` without systemd:
an entry file started by its path refuses to run (exit 78).
"""

import importlib
import subprocess
from pathlib import Path
from types import ModuleType


def install(gate: ModuleType) -> None:
    # The ops tree is on the path of the process under test, not of mypy.
    child_command = importlib.import_module("runtime.context").child_command

    def start(path: Path) -> None:
        state = gate.read(path)
        command = child_command("merge-gate", "--state", str(path)).argv
        with path.with_name("controller.log").open("ab") as log:
            subprocess.Popen(
                command,
                cwd=state["checkout"],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )

    gate.__dict__["start"] = start

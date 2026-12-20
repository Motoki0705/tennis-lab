import importlib.util
from pathlib import Path

BUNDLE = Path("knowledge/runs/run-ball-sequential-length-20261025")


def load_script(name):
    spec = importlib.util.spec_from_file_location(
        f"sequential_{name}", BUNDLE / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

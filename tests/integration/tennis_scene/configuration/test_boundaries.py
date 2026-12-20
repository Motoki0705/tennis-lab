from __future__ import annotations

import subprocess
import sys
from textwrap import dedent

from src.utils.paths import PROJECT_ROOT


def test_configuration_imports_keep_saved_batch_and_visualization_isolated() -> None:
    script = dedent("""
        import importlib
        import sys

        pipeline = "src.tennis_scene.configuration.pipeline"
        importlib.import_module("src.tennis_scene.multiview_scene.configuration")
        unexpected = sys.modules.keys() & {
            pipeline,
            "src.tennis_scene.configuration.dataset",
            "src.submodules.models.ecpose.runtime",
            "src.submodules.models.fasthmr.assets",
            "src.tennis_scene.pipeline.components.ball_detection",
        }
        assert not unexpected, sorted(unexpected)

        importlib.import_module(pipeline)
        renderers = {
            name
            for name in sys.modules
            if name in {"matplotlib.pyplot", "src.utils.rendering"}
            or name.startswith("src.utils.rendering.")
            or (name.startswith("src.") and "visualization" in name.split("."))
        }
        assert not renderers, sorted(renderers)
    """)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr

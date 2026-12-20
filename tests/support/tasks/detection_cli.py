from __future__ import annotations

import importlib
from types import ModuleType

SCRIPTS: tuple[tuple[str, str, str, int], ...] = (
    ("ball_detection", "review_dataset", "review", 8776),
    ("ball_detection", "inference_ui", "inference", 8777),
    ("court_detection", "review_dataset", "review", 8774),
    ("court_detection", "inference_ui", "inference", 8775),
)


def _script_module(task: str, script: str) -> ModuleType:
    if task == "ball_detection":
        handler = {"review_dataset": "review", "inference_ui": "inference"}[script]
        return importlib.import_module(f"src.tasks.ball_detection.visualization.{handler}.cli")
    return importlib.import_module(f"src.tasks.{task}.scripts.{script}")

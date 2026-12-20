from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("task", ["ball_detection", "court_detection"])
def test_detection_worker_dispatch(task, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from src.tasks.base.visualization.inference_queue import execute_request

    backend = Mock()
    backend.infer.return_value = {"items": [], "metrics": {"distance": None}}
    constructor = Mock(return_value=backend)
    module = SimpleNamespace(DetectionService=constructor)
    monkeypatch.setattr("importlib.import_module", lambda name: module)
    result = execute_request(
        {
            "task": task,
            "service": {"project_root": "/repo"},
            "request": {"checkpoint": "c", "scene": "s", "device": "cuda"},
        }
    )
    constructor.assert_called_once_with(project_root=Path("/repo"))
    backend.infer.assert_called_once_with(checkpoint="c", scene="s", device="cuda")
    assert b'"distance": null' in result

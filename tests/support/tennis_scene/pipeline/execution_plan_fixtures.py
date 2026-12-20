from __future__ import annotations

from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ComponentNode,
)
from tests.support.tennis_scene.execution_plan import (
    Model,
    RecordingStore,
)


def recording_store(spec: ClipExecution) -> RecordingStore:
    assert isinstance(spec.store, RecordingStore)
    return spec.store


def model(node: ComponentNode) -> Model:
    assert isinstance(node.component, Model)
    return node.component

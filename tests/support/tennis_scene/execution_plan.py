from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.pipeline.contracts import (
    AssemblyContext,
    ClipSource,
    ComponentIO,
    InputPort,
    SourceVideo,
)
from src.tennis_scene.pipeline.runtime.execution_plan import (
    ClipExecution,
    ComponentNode,
)
from src.tennis_scene.pipeline.runtime.inference_runtime import (
    InferenceComponent,
    ModelBorrower,
    ModelSpec,
)
from src.tennis_scene.pipeline.storage.clip_store import (
    ArtifactReader,
    ArtifactRef,
    ClipStore,
)


@dataclass(frozen=True)
class Reading:
    clip_id: str
    values: NDArray[np.float32]


@dataclass(frozen=True)
class Request:
    clip_id: str
    previous: Reading | None


@dataclass(frozen=True)
class Assembler:
    version: int = 1

    def assemble(self, context: AssemblyContext, artifacts: Mapping[str, Any]) -> Request:
        return Request(context.source.clip_id, artifacts.get("previous"))


class Model(InferenceComponent[Request, Reading]):
    def __init__(self, offset: float, *, downstream: bool = False) -> None:
        self.calls = 0
        self.offset = offset
        self.io = ComponentIO("reading", Request, Reading, {"previous": InputPort("reading")} if downstream else {}, "reading")

    def process(self, inputs: Request) -> Reading:
        self.calls += 1
        if inputs.previous is None:
            values = np.array([self.offset, self.offset + 3], np.float32)
        else:
            assert inputs.previous.clip_id == inputs.clip_id
            values = inputs.previous.values * 2
        return Reading(inputs.clip_id, values)

    def model_specs(self) -> Mapping[str, ModelSpec[Any]]:
        return {}

    def process_with_models(self, inputs: Request, models: ModelBorrower) -> Reading:
        return self.process(inputs)


class RecordingStore(ClipStore):
    def __init__(self, root: Path, clip_id: str) -> None:
        super().__init__(root, {"clip_id": clip_id}, memory_entries=0)
        self.lookups: Counter[str] = Counter()
        self.loads: Counter[str] = Counter()

    def active(self, node: str) -> ArtifactRef | None:
        self.lookups[node] += 1
        return super().active(node)

    def load(self, reference: ArtifactRef, codec: ArtifactReader[Any], *,
             reserve: Callable[[int], None] | None = None) -> Any:
        self.loads[reference.artifact_id] += 1
        return super().load(reference, codec, reserve=reserve)


def clip(tmp_path: Path, clip_id: str = "a", offset: float = 2) -> ClipExecution:
    source = ClipSource(clip_id, (SourceVideo("cam0", tmp_path / f"{clip_id}.mp4", clip_id, 2, 30., 64, 36),))
    context = AssemblyContext(source)
    first, second, separate = Model(offset), Model(offset, downstream=True), Model(offset + 10)
    nodes = (
        ComponentNode("first", first, first.io, Assembler(), {}, context,
                      {"model": {"kind": "convnext"}, "preprocessing": {"channels": 2}}, "test1"),
        ComponentNode("second", second, second.io, Assembler(), {"previous": "first"}, context, {}, "test1"),
        ComponentNode("separate", separate, separate.io, Assembler(), {}, context, {}, "test1"),
    )
    return ClipExecution(clip_id, nodes, RecordingStore(tmp_path / clip_id, clip_id))

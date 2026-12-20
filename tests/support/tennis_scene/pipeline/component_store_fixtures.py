from __future__ import annotations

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
    ComponentNode,
)


@dataclass(frozen=True)
class Values:
    numbers: NDArray[np.float32]
    camera_ids: tuple[str, ...]


@dataclass(frozen=True)
class Input:
    previous: Values | None


@dataclass(frozen=True)
class Assembler:
    version: int = 1

    def assemble(self, context: AssemblyContext, artifacts: Any) -> Input:
        return Input(artifacts.get("previous"))


class Model:
    def __init__(self, *, downstream: bool = False) -> None:
        self.calls = 0
        self.io = ComponentIO("values", Input, Values, {"previous": InputPort("values")} if downstream else {}, "values")

    def process(self, inputs: Input) -> Values:
        self.calls += 1
        numbers = np.arange(4, dtype=np.float32) if inputs.previous is None else inputs.previous.numbers * 2
        return Values(numbers, ("cam0", "cam1"))


def context(tmp_path: Path) -> AssemblyContext:
    return AssemblyContext(ClipSource("clip", (SourceVideo("cam0", tmp_path / "cam0.mp4", "media_hash", 4, 30., 640, 480),)))


def node(name: str, model: Model, ctx: AssemblyContext, dependency: str | None = None) -> ComponentNode:
    return ComponentNode(name, model, model.io, Assembler(), {} if dependency is None else {"previous": dependency}, ctx, {}, "implementation1")

"""Declared execution, immutable publication and memory/disk input equivalence."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.tennis_scene.pipeline.runtime.runner import ComponentRunner
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from tests.support.tennis_scene.pipeline.component_store_fixtures import (
    Input,
    Model,
    Values,
    context,
    node,
)


def test_replacing_implementation_uses_same_io_and_invalidates_its_outputs(tmp_path: Path) -> None:
    class ChangedModel(Model):
        def process(self, inputs: Input) -> Values:
            self.calls += 1
            return Values(np.arange(4, dtype=np.float32) + 10, ("cam0", "cam1"))
    old, new, downstream = Model(), ChangedModel(), Model(downstream=True)
    ctx = context(tmp_path)
    store = ClipStore(tmp_path / "store", {"clip": "clip"})
    original = [node("first", old, ctx), node("second", downstream, ctx, "first")]
    ComponentRunner(original, store).run()
    replaced = [node("first", new, ctx), original[1]]
    runner = ComponentRunner(replaced, store)
    runner.run()
    np.testing.assert_array_equal(runner.output("second").numbers, (np.arange(4) + 10) * 2)
    assert old.calls == new.calls == 1 and downstream.calls == 2

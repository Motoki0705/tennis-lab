from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from src.tennis_scene.pipeline.components.ball.ball_detection import BallDetectionModule
from src.tennis_scene.pipeline.contracts import AssemblyContext, ClipSource, SourceVideo
from src.tennis_scene.pipeline.input_assembly.preprocessing import (
    BallDetectionInputAssembler,
)
from src.tennis_scene.pipeline.runtime.execution_plan import ComponentNode
from src.tennis_scene.pipeline.runtime.inference_runtime import model_identities
from src.tennis_scene.pipeline.runtime.model_assets import file_identity
from src.tennis_scene.pipeline.runtime.runner import ComponentRunner
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.utils.io import json_value
from tests.unit.tennis_scene.pipeline.components.test_ball_detection import (
    _process,
)
from tests.unit.tennis_scene.pipeline.config_factories import (
    make_ball_config,
    materialize_model_weights,
)


def test_artifact_roundtrip_is_exact_and_load_only_does_not_infer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = _process(tmp_path, monkeypatch, num_frames=3)
    module = BallDetectionModule(make_ball_config(tmp_path))
    materialize_model_weights(module)
    monkeypatch.setattr(module, "process_with_models", lambda _inputs, _models: output)
    source = ClipSource("clip", (SourceVideo("near", tmp_path / "near.mp4", "hash", 3, 30., 6, 4),))
    context = AssemblyContext(source, "near")
    node = ComponentNode("ball_detection/near", module, module.io, BallDetectionInputAssembler(), {},
                         context, {'models': model_identities(module.model_specs(), file_identity)}, "test")
    store = ClipStore(tmp_path / "store", json_value(source), memory_entries=0)
    runner = ComponentRunner([node], store)
    runner.run()
    reference = runner.references[node.name]
    assert (reference.schema, reference.version) == ("ball_detections", 2)
    monkeypatch.setattr(module, "process_with_models", lambda _inputs, _models: pytest.fail("load-only must not infer"))
    resumed = ComponentRunner([replace(node, source="load")], ClipStore(store.root, json_value(source), memory_entries=0))
    resumed.run()
    restored = resumed.output(node.name)
    assert restored.evidence is not None and output.evidence is not None
    assert restored.evidence.config == output.evidence.config
    for field in fields(output.evidence):
        before, after = getattr(output.evidence, field.name), getattr(restored.evidence, field.name)
        if isinstance(before, np.ndarray):
            np.testing.assert_array_equal(after, before)
            assert not after.flags.writeable
    assert resumed.statuses[node.name] == "loaded"
    # A v1 consumer cannot load a v2 artifact (and vice versa).
    with pytest.raises(ValueError, match="contract mismatch"):
        ComponentRunner([replace(node, io=replace(node.io, version=1), source="load")], store).run()

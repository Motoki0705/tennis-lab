"""Point selection reuses a pinned detector artifact without running its producer."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.tennis_scene.pipeline.runtime.execution_plan import ExecutionPlan
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.unsegmented import components
from src.tennis_scene.unsegmented.ball import (
    COMPONENT_RECEIPT_SCHEMA,
    load_detector_points,
    read_ball_receipt,
)
from src.utils.io import json_value, write_json_atomic
from tests.unit.tennis_scene.pipeline.test_execution_plan import Reading, clip, model


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("status", "failed"),
        ("inputs_sha256", "f" * 64),
        ("targets", ["ball_points"]),
    ],
)
def test_replay_rejects_incomplete_or_unrelated_receipts(
    tmp_path: Path, field: str, changed: object
) -> None:
    pin = "a" * 64
    path = tmp_path / "receipt.json"
    data = {
        "schema": COMPONENT_RECEIPT_SCHEMA,
        "status": "complete",
        "targets": ["ball_detection", "ball_points"],
        "video_id": "video_000",
        "inputs_sha256": pin,
    }
    write_json_atomic(path, {**data, field: changed})
    with pytest.raises(ValueError, match="complete and pin"):
        read_ball_receipt(path, video_id="video_000", inputs_sha256=pin)


def test_point_replay_loads_the_detector_from_the_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = clip(tmp_path, "video_000/chunk_0000000")
    detect = replace(fixture.nodes[0], name="ball_detection/cam0")
    points = replace(
        fixture.nodes[1], name="ball_points/cam0", bindings={"previous": detect.name}
    )
    source = detect.context.source
    prepared: Any = SimpleNamespace(media=SimpleNamespace(source=source))
    cfg: Any = object()
    targets = components.BALL_STAGES
    monkeypatch.setattr(
        components, "standard_definition", lambda *_args, **_kwargs: (detect, points)
    )

    original = components._clip_execution(
        prepared, tmp_path / "store", cfg, "test1", targets, targets, None, None, None
    )
    PlanExecutor(ExecutionPlan([original])).run()
    ref = original.store.active(detect.name)
    assert ref is not None
    replay: dict[str, Any] = {
        "code_identity": "test1",
        "clips": {source.clip_id: {detect.name: {"reference": json_value(ref)}}},
    }

    monkeypatch.setattr(
        components,
        "standard_definition",
        lambda *_args, **_kwargs: (
            replace(detect, implementation="test2"),
            replace(points, implementation="test2", settings={"selector": "wasb"}),
        ),
    )
    repeated = components._clip_execution(
        prepared, tmp_path / "store", cfg, "test2", targets, targets, None, None, replay
    )
    plan = ExecutionPlan([repeated])
    PlanExecutor(plan).run()
    assert model(detect).calls == 1
    assert model(points).calls == 2
    assert plan.references[(source.clip_id, detect.name)] == ref
    assert plan.statuses[(source.clip_id, detect.name)] == "loaded"

    replay["clips"][source.clip_id][detect.name]["reference"]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="saved detector reference changed"):
        components._clip_execution(
            prepared,
            tmp_path / "store",
            cfg,
            "test2",
            targets,
            targets,
            None,
            None,
            replay,
        )

    # A receipt can also pin an imported artifact with the same detector schema.
    annotation_ref = original.store.publish(
        detect.name,
        original.store.load(ref, ArtifactCodec(Reading)),
        ArtifactCodec(Reading),
        schema=detect.io.output_schema,
        version=detect.io.version,
        identity={"annotation_sha256": "a" * 64},
        dependencies={},
        provenance={"origin": "import", "importer": "ball_annotations"},
    )
    replay["clips"][source.clip_id][detect.name]["reference"] = json_value(
        annotation_ref
    )
    imported = components._clip_execution(
        prepared, tmp_path / "store", cfg, "test2", targets, targets, None, None, replay
    )
    with pytest.raises(
        ValueError, match="ball_detection/cam0 requires component origin"
    ):
        PlanExecutor(ExecutionPlan([imported])).run()


@pytest.mark.parametrize("origin", ["import", "load"])
def test_point_read_rejects_unexecuted_detectors(tmp_path: Path, origin: str) -> None:
    fixture = clip(tmp_path)
    source = fixture.nodes[0].context.source
    store = ClipStore(tmp_path / "ball", json_value(source))
    # Only the detector descriptor is needed because validation precedes decoding.
    node = "ball_detection/cam0"
    ref = store.publish(
        node,
        Reading(source.clip_id, np.zeros(2, np.float32)),
        ArtifactCodec(Reading),
        schema="ball_detections",
        version=2,
        identity={"annotation_sha256": "a" * 64},
        dependencies={},
        provenance={"origin": origin},
    )
    with pytest.raises(
        ValueError,
        match=f"requires completed component execution, got complete/{origin}",
    ):
        load_detector_points(store.root, source, {node: json_value(ref)})

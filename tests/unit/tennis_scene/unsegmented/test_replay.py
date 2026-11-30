"""Point selection reuses a pinned detector artifact without running its producer."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.tennis_scene.pipeline.runtime.execution_plan import ExecutionPlan
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.unsegmented import components
from src.tennis_scene.unsegmented.ball import read_ball_receipt
from src.utils.io import json_value, write_json_atomic
from tests.unit.tennis_scene.pipeline.test_execution_plan import clip, model


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("status", "failed"),
        ("dataset_sha256", "f" * 64),
        ("targets", ["ball_points"]),
    ],
)
def test_replay_rejects_incomplete_or_unrelated_receipts(
    tmp_path: Path, field: str, changed: object
) -> None:
    pin = "a" * 64
    path = tmp_path / "receipt.json"
    data = {
        "schema": "unsegmented_components_v1",
        "status": "complete",
        "targets": ["ball_detection", "ball_points"],
        "video_id": "video_000",
        "dataset_sha256": pin,
    }
    write_json_atomic(path, {**data, field: changed})
    with pytest.raises(ValueError, match="complete and pin"):
        read_ball_receipt(path, video_id="video_000", dataset_sha256=pin)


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

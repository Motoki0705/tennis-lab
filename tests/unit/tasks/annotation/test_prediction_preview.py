from __future__ import annotations

from pathlib import Path

import pytest

from src.tasks.annotation.contracts import (
    OperationInput,
    PredictionPreviewOperation,
)
from src.tasks.annotation.prediction_preview import preview_prediction
from src.tasks.ball_detection.annotation.contracts import BallPredictions
from src.tasks.base.annotation.artifacts import (
    read_document,
    write_document,
)
from src.tasks.base.annotation.images.contracts import (
    PageView,
)
from src.tasks.base.annotation.predictions import PredictionReceipt
from tests.support.tasks.prediction_preview import operation, prepared


@pytest.mark.parametrize("state", ["reviewing", "adopted", "pending"])
def test_preview_rejects_non_preview_states(tmp_path: Path, state: str) -> None:
    env, prediction, _ = prepared(tmp_path, "ball")
    with env.service.registry.transaction() as db:
        db.execute("UPDATE annotation_tasks SET state=?", (state,))
    with pytest.raises(ValueError, match="unreviewed"):
        preview_prediction(env.layout, env.plan, operation(prediction, "ball"))


@pytest.mark.parametrize("field,value", [("x", 64.0), ("source_pts", -1), ("score", 0.25)])
def test_task_payload_is_validated_even_for_plain_image(
    tmp_path: Path, field: str, value: float
) -> None:
    env, reference, _ = prepared(tmp_path, "ball")
    receipt = read_document(env.layout, reference, PredictionReceipt)
    payload = read_document(env.layout, receipt.prediction.artifact, BallPredictions)
    rows = (payload.rows[0].model_copy(update={field: value}), *payload.rows[1:])
    payload_ref = write_document(
        env.layout,
        env.layout.path("campaigns", "altered.json"),
        payload.model_copy(update={"rows": rows}),
    )
    altered = receipt.model_copy(
        update={
            "prediction": receipt.prediction.model_copy(
                update={"artifact": payload_ref}
            )
        }
    )
    altered_ref = write_document(
        env.layout, env.layout.path("campaigns", "altered-receipt.json"), altered
    )
    with env.service.registry.transaction() as db:
        db.execute(
            "UPDATE annotation_predictions SET receipt=?",
            (altered_ref.canonical_bytes().decode(),),
        )
    with pytest.raises(ValueError):
        preview_prediction(
            env.layout, env.plan, operation(altered_ref, "ball", drawing="plain")
        )
    assert not env.layout.path("annotations", "rendered").exists()


@pytest.mark.parametrize("frames,right", [((32,), 64), ((0,), 65)])
def test_clip_bounds_are_not_clamped(
    tmp_path: Path, frames: tuple[int, ...], right: int
) -> None:
    env, reference, _ = prepared(tmp_path, "ball")
    with pytest.raises(ValueError, match="outside"):
        preview_prediction(
            env.layout,
            env.plan,
            operation(reference, "ball", frames=frames, right=right),
        )


def test_crowded_player_proposals_are_not_silently_truncated(tmp_path: Path) -> None:
    env, reference, _ = prepared(tmp_path, "player", count=33)
    with pytest.raises(ValueError, match="at most 32"):
        preview_prediction(env.layout, env.plan, operation(reference, "player"))


def test_operation_input_caps_and_disallows_caller_drawings(tmp_path: Path) -> None:
    _env, reference, plan = prepared(tmp_path, "ball")
    op = operation(reference, "ball")
    assert OperationInput(plan=plan, operation=op).stage == "render"
    value = op.model_dump()
    value["view"]["tiles"][0]["drawings"] = [{"kind": "point", "x": 0.0, "y": 0.0}]
    with pytest.raises(ValueError, match="Extra inputs"):
        PredictionPreviewOperation.model_validate(value)
    view = op.view.model_dump()
    view.update(tiles=view["tiles"] * 8, columns=4, tile_width=1024, tile_height=1024)
    with pytest.raises(ValueError, match="pixel budget"):
        PageView.model_validate(view)

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tasks.base.annotation.artifacts import (
    read_document,
    write_document,
)
from src.tasks.player_detection.annotation.contracts import (
    PlayerPredictions,
)
from src.tasks.player_detection.annotation.inference import (
    PlayerPredictionAdapter,
    observation_id,
)
from tests.support.tasks.player_proposals import Fixture, example


class SpyDino:
    loads = 0
    frames: list[NDArray[np.uint8]] = []
    invalid = False

    def __init__(self, *_args: object) -> None:
        type(self).loads += 1

    def __call__(self, frame: NDArray[np.uint8]) -> SimpleNamespace:
        type(self).frames.append(frame.copy())
        if len(type(self).frames) % 2 == 0:
            return SimpleNamespace(
                boxes_xyxy=np.empty((0, 4), np.float32), scores=np.empty(0, np.float32)
            )
        return SimpleNamespace(
            boxes_xyxy=np.array(
                [[1.0, 2.0, 64.0, 32.0], [4.0, 5.0, 16.0, 20.0]], np.float32
            ),
            scores=np.array([0.9, np.nan if self.invalid else 0.7], np.float32),
        )

    def close(self) -> None:
        pass


@pytest.fixture
def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fixture:
    SpyDino.loads, SpyDino.frames, SpyDino.invalid = 0, [], False
    monkeypatch.setattr(
        "src.tasks.player_detection.annotation.inference.DinoPredictor", SpyDino
    )
    return example(tmp_path)


def test_native_boxes_empty_rows_bgr_pts_and_cache(fixture: Fixture) -> None:
    adapter = PlayerPredictionAdapter()
    reference = adapter.produce(
        fixture.layout, fixture.context, fixture.manifest, fixture.directory
    )
    adapter.validate(fixture.layout, fixture.context, fixture.manifest, reference)
    result = read_document(fixture.layout, reference, PlayerPredictions)
    assert len(result.rows) == 4 and [len(row.observations) for row in result.rows] == [
        2,
        0,
        2,
        0,
    ]
    assert result.output_kind == "bbox_proposals_unreviewed"
    assert all("reviewed" not in row.model_dump() for row in result.rows)
    assert SpyDino.loads == 1 and len(SpyDino.frames) == 4
    assert SpyDino.frames[0].shape == (32, 64, 3)
    assert (
        SpyDino.frames[0][:, :, 2].mean() > 190
        and SpyDino.frames[0][:, :, 0].mean() < 5
    )
    ids = []
    for row, frame in zip(result.rows, fixture.manifest.frames, strict=True):
        assert row.source_pts == frame.source_pts and row.clip_pts == frame.clip_pts
        for rank, proposal in enumerate(row.observations):
            assert proposal.observation_id == observation_id(
                fixture.context, row.frame_index, rank
            )
            ids.append(proposal.observation_id)
    assert len(ids) == len(set(ids))
    box = result.rows[0].observations[0].box
    assert (box.x1, box.y1, box.x2, box.y2) == (1.0, 2.0, 64.0, 32.0)
    assert result.rows[0].observations[1].confidence == float(np.float32(0.7))
    assert (
        PlayerPredictionAdapter().produce(
            fixture.layout, fixture.context, fixture.manifest, fixture.directory
        )
        == reference
    )
    assert SpyDino.loads == 1 and len(SpyDino.frames) == 4
    adapter.close()


def test_nonfinite_output_is_not_published(fixture: Fixture) -> None:
    SpyDino.invalid = True
    with pytest.raises(ValueError, match="nonfinite"):
        PlayerPredictionAdapter().produce(
            fixture.layout, fixture.context, fixture.manifest, fixture.directory
        )
    assert not (fixture.directory / "boxes.json").exists()


@pytest.mark.parametrize("kind", ["identity", "pts", "coordinates", "score"])
def test_corrupted_prediction_is_rejected(fixture: Fixture, kind: str) -> None:
    adapter = PlayerPredictionAdapter()
    reference = adapter.produce(
        fixture.layout, fixture.context, fixture.manifest, fixture.directory
    )
    result = read_document(fixture.layout, reference, PlayerPredictions)
    row = result.rows[0]
    proposal = row.observations[0]
    if kind == "identity":
        proposal = proposal.model_copy(update={"observation_id": "f" * 64})
    elif kind == "score":
        proposal = proposal.model_copy(update={"confidence": 0.1})
    elif kind == "coordinates":
        proposal = proposal.model_copy(
            update={"box": proposal.box.model_copy(update={"x2": 65.0})}
        )
    row = row.model_copy(update={"observations": (proposal, *row.observations[1:])})
    if kind == "pts":
        row = row.model_copy(update={"source_pts": row.source_pts + 1})
    broken = write_document(
        fixture.layout,
        fixture.directory / f"bad-{kind}.json",
        result.model_copy(update={"rows": (row, *result.rows[1:])}),
    )
    with pytest.raises(ValueError):
        adapter.validate(fixture.layout, fixture.context, fixture.manifest, broken)


def test_cache_context_and_input_hash_are_not_swapped(fixture: Fixture) -> None:
    adapter = PlayerPredictionAdapter()
    adapter.produce(
        fixture.layout, fixture.context, fixture.manifest, fixture.directory
    )
    other = fixture.context.model_copy(
        update={"model": fixture.context.model.model_copy(update={"version": "other"})}
    )
    with pytest.raises(ValueError, match="source/config"):
        adapter.produce(fixture.layout, other, fixture.manifest, fixture.directory)
    fixture.layout.artifact_path(fixture.manifest.media).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        adapter.produce(
            fixture.layout,
            fixture.context,
            fixture.manifest,
            fixture.directory / "uncached",
        )
    assert SpyDino.loads == 1

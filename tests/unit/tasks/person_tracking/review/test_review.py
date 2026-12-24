"""Missing tracking states, current data bindings and read-only HTTP boundaries."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tasks.person_tracking.review.model import runs
from src.tasks.person_tracking.review.service import TrackingReviewService
from src.tasks.person_tracking.review.sources import (
    SELECTION_CONTRACT,
    TRACKS_CONTRACT,
    CheckedFile,
)
from src.tasks.person_tracking.scripts.review_dataset import PATH_BOUNDARY
from src.tennis_scene.pipeline.components.people.person_tracking import (
    PersonTrackingModule,
)
from src.tennis_scene.pipeline.components.people.player_selection import (
    PlayerSelectionModule,
)
from src.utils.configuration.inventory import EXPECTED_RUNTIME_BOUNDARIES
from tests.support.tasks.person_tracking.review import (
    campaign_fixture as campaign_fixture,
)
from tests.support.tasks.person_tracking.review import resolver
from tests.support.tasks.person_tracking.review_cases.review_fixtures import (
    sample,
)


def test_missing_frame_has_no_box_crop_or_id_assignment() -> None:
    sequence = sample()
    frame = sequence.frame_info(2)["tracks"][0]
    assert frame["state"] == "missing" and frame["box"] is None
    assert frame["assignment"] is None and frame["detection_row"] is None
    assert frame["previous_observed"] == 1 and frame["next_observed"] == 3
    assert sequence.summary()["labelled_observations"] == 3
    assert sequence.summary()["saved_synthetic"] is None
    assert sequence.summary()["events"] == [
        {
            "kind": "observation_gap",
            "track_id": 3,
            "start": 2,
            "stop": 3,
            "previous": 1,
            "next": 3,
            "synthetic_frames": 0,
        }
    ]


def test_saved_synthetic_box_stays_outside_observations_selection_and_labels() -> None:
    sequence = sample(synthetic=True)
    frame = sequence.frame_info(2)["tracks"][0]
    assert frame["state"] == "interpolated" and frame["box"] == [1, 2, 13, 27]
    assert frame["assignment"] is None and frame["selected"] is False
    assert (
        sequence.summary()["observations"]
        == sequence.summary()["labelled_observations"]
        == 3
    )
    assert sequence.summary()["saved_synthetic"] == 1
    assert sequence.summary()["tracks"][0]["synthetic_runs"] == [[2, 3]]
    with pytest.raises(ValueError, match="Synthetic boxes require"):
        replace(sequence, reconstructed_boxes=None)
    with pytest.raises(ValueError, match="separate"):
        replace(sequence, interpolated=np.ones((1, 4), bool))


@pytest.mark.parametrize("change", ["rows", "pts", "selected"])
def test_axis_or_observation_mask_conflicts_fail_closed(change: str) -> None:
    sequence = sample()
    with pytest.raises(ValueError):
        if change == "rows":
            replace(sequence, detection_rows=np.array([[0, 1, 2, 3]], np.int64))
        elif change == "pts":
            replace(sequence, pts=np.array([0, 1, 1, 3], np.int64))
        else:
            replace(sequence, selected=np.ones((1, 4), bool))


def test_run_intervals_preserve_single_frame_gaps_and_empty_masks() -> None:
    assert runs(np.array([False, True, False, True, True, False], bool)) == [
        [1, 2],
        [3, 5],
    ]
    assert runs(np.zeros(4, bool)) == []


def test_cli_has_registered_path_boundary_and_rejects_relative_or_escaped_inputs(
    tmp_path: Path,
) -> None:
    paths = resolver(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "outputs/store").mkdir(parents=True)
    arguments: dict[str, Any] = {
        "data_root": tmp_path / "data",
        "artifact_root": tmp_path / "outputs",
        "stores": [tmp_path / "outputs/store"],
    }
    boundary = next(
        item
        for item in EXPECTED_RUNTIME_BOUNDARIES
        if item.module == "src.tasks.person_tracking.scripts.review_dataset"
    )
    assert boundary.validator_key == PATH_BOUNDARY.name
    assert (
        len(PATH_BOUNDARY.validate(arguments, resolver=paths).declared_many("stores"))
        == 1
    )
    with pytest.raises(ValueError, match="absolute"):
        PATH_BOUNDARY.validate(
            {**arguments, "stores": [Path("outputs/store")]}, resolver=paths
        )
    with pytest.raises(ValueError):
        PATH_BOUNDARY.validate(
            {**arguments, "stores": [tmp_path / "data"]}, resolver=paths
        )


def test_campaign_pair_and_unused_references_are_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This synthetic root has no worktree DATA alias or host storage policy.
    monkeypatch.setattr("src.utils.configuration.local_storage.POLICY_CONFIG", tmp_path / "no-policy.toml")
    with pytest.raises(ValueError):
        TrackingReviewService(resolver=resolver(tmp_path), pose_datasets=(tmp_path,))
    with pytest.raises(ValueError, match="Supply"):
        TrackingReviewService(resolver=resolver(tmp_path))


def test_component_reader_accepts_what_the_pipeline_publishes_now() -> None:
    tracks, selection = PersonTrackingModule.io, PlayerSelectionModule.io
    assert (tracks.output_schema, tracks.version) == TRACKS_CONTRACT
    assert (selection.output_schema, selection.version) == SELECTION_CONTRACT


def test_checked_file_detects_mutation(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    path.write_text("{}")
    checked = CheckedFile.open(path)
    path.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="changed"):
        checked.unchanged()

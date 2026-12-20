import importlib.util
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tasks.person_tracking.features import FeatureConfig
from src.tennis_scene.multiview_scene.inputs import assemble_players
from src.tennis_scene.multiview_tracking import slot_assignment
from src.tennis_scene.multiview_tracking.schema import (
    TrackingConfig,
)
from src.tennis_scene.multiview_tracking.storage import publish_tracks, read_tracks
from src.tennis_scene.multiview_tracking.tracking import (
    track_with_diagnostics,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.utils.io import json_value
from src.utils.paths import PROJECT_ROOT
from tests.support.tennis_scene.multiview_tracking.tracking_fixtures import (
    Person,
    _fixed_stage_one,
    _projected_source_rows,
    candidates,
)


@pytest.mark.parametrize(
    ("timeout_call", "primary_status"),
    [(1, "time_limit_feasible"), (2, "optimal")],
    ids=["primary-timeout", "edge-exclusion-timeout"],
)
def test_unproven_join_ambiguity_survives_readback_scoring_and_scene(
    timeout_call: int,
    primary_status: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline = []
    identities = []
    for frame in range(32):
        row = []
        if frame < 5 or 12 <= frame < 17:
            row.append(Person(1, -3))
            identities.append(0 if frame < 5 else 2)
        timeline.append([*row, Person(0, 3)])
        identities.append(1)
    inputs = candidates(timeline)
    _fixed_stage_one(monkeypatch, identities)
    settings = TrackingConfig(1)
    views = _projected_source_rows(inputs)
    original = slot_assignment.milp
    calls = 0

    def limited(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        result = original(*args, **kwargs)
        assert result.success
        if calls == timeout_call:
            result.status = 1
            result.success = False
        return result

    monkeypatch.setattr(slot_assignment, "milp", limited)
    tracks, diagnostics = track_with_diagnostics(
        inputs, fps=10, config=settings, views=views
    )
    assert diagnostics is not None
    source = ClipSource(
        "video_000/clip_000",
        tuple(
            SourceVideo(cam, tmp_path / f"{cam}.mp4", "2" * 64, 32, 10.0, 1200, 800)
            for cam in inputs.camera_ids
        ),
    )
    upstream = ArtifactRef(
        "3" * 64, "4" * 64, "components/raw.json", "frame_pose_candidates", "5" * 64, 1
    )
    ref = publish_tracks(tmp_path, source, upstream, settings, tracks, diagnostics)
    restored = read_tracks(tmp_path, expected_artifact_id=ref.artifact_id)
    provenance = ClipStore(tmp_path, json_value(source)).descriptor(ref)["provenance"]
    solver = provenance["slot_solver"][0]
    assert solver["status"] == primary_status
    assert solver["margin_calls"] == timeout_call - 1
    assert solver["unresolved_margins"] == 1
    slot = provenance["fragment_integration"]["slots"][0]
    (join,) = slot["joins"]
    assert join["objective_margin"] is None and join["ambiguous"]
    assert not join["split_continuation"]
    assert (join["last_observed_frame"], join["first_observed_frame"]) == (4, 12)

    track_id = slot["track_id"]
    frames: NDArray[np.int64] = np.repeat(np.arange(32), np.diff(restored.frame_offsets))
    joined = (restored.track_ids == track_id) & (frames >= 5) & (frames <= 12)
    assert joined.sum() == 8 and restored.observed[joined].sum() == 1
    assert (restored.temporal_margin[joined] == -1).all()
    assert restored.id_ambiguous[joined].all()
    assert not restored.id_ambiguous[
        (restored.track_ids == track_id) & (frames == 0)
    ].any()

    run = PROJECT_ROOT / "knowledge/runs/run-i2749-multiview-tracking-ablation"
    spec = importlib.util.spec_from_file_location("benchmark", run / "benchmark.py")
    assert spec is not None and spec.loader is not None
    benchmark = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "benchmark", benchmark)
    spec.loader.exec_module(benchmark)
    evaluate = runpy.run_path(str(run / "evaluate.py"))
    trial = evaluate["TrialFrame"]
    selected = ("A", "B")
    metrics = evaluate["score"](
        selected,
        [
            trial(
                frame,
                selected,
                dict(
                    zip(
                        range(*inputs.frame_offsets[frame : frame + 2]),
                        selected,
                        strict=True,
                    )
                ),
                {},
                frozenset(selected),
            )
            for frame in (4, 12)
        ],
        restored,
    )
    assert metrics["precision_coverage"]["all"]["count"] == 4
    assert metrics["precision_coverage"]["unambiguous"]["count"] == 3

    rows: NDArray[np.int64] = np.arange(len(identities), dtype=np.int64)
    scene = assemble_players(
        source,
        restored,
        inputs,
        tuple(
            PersonDetectionOutput(
                cam, offsets, boxes, np.ones(len(rows), np.float32), rows
            )
            for cam, offsets, boxes in zip(
                inputs.camera_ids, inputs.detection_offsets, views.boxes, strict=True
            )
        ),
        tuple(
            PersonPoseFeaturesOutput(cam, offsets, rows, poses, "a" * 64, "b" * 64)
            for cam, offsets, poses in zip(
                inputs.camera_ids, inputs.detection_offsets, views.poses, strict=True
            )
        ),
        players_per_side=1,
        threshold=0.25,
        crops=FeatureConfig(),
    )
    side = restored.selection.selected_track_ids.index(track_id)
    np.testing.assert_array_equal(
        np.flatnonzero(scene.id_ambiguous[side]), np.arange(5, 13)
    )

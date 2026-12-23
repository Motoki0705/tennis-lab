"""The gallery shows what a match store holds, as the producers save it."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.typing import NDArray

from src.tasks.person_tracking.features import FeatureConfig
from src.tennis_scene.ball_positions import STATES, BallPositionObservations
from src.tennis_scene.multiview_pose import schema as pose
from src.tennis_scene.multiview_pose.schema import FramePoseCandidates
from src.tennis_scene.multiview_scene.inputs import INPUT_NODE, assemble_players
from src.tennis_scene.multiview_scene.recipe import FrozenInput
from src.tennis_scene.multiview_tracking import schema as tracking
from src.tennis_scene.multiview_tracking.schema import PoseTracks
from src.tennis_scene.pipeline.storage.clip_store import ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.schema import SceneResult
from src.tennis_scene.visualization.review.gallery import RENDERERS, Review
from src.tennis_scene.visualization.review.rendering import ball_events
from src.utils.io import json_value
from tests.support.tennis_scene.annotations import with_fixture_ball_events
from tests.support.tennis_scene.multiview_scene.scene_inputs import (
    two_players_with_a_gap,
)
from tests.unit.tennis_scene.conftest import v2_scene as v2_scene


def test_gallery_reads_the_versions_that_the_match_stages_write() -> None:
    frozen = FrozenInput.io
    for node, schema, version in (
        (pose.NODE, pose.SCHEMA, pose.VERSION),
        (tracking.NODE, tracking.SCHEMA, tracking.VERSION),
        (frozen.name, frozen.output_schema, frozen.version),
    ):
        assert version in RENDERERS[node][schema][0]


@pytest.fixture
def match_store(tmp_path: Path) -> ClipStore:
    """Two players over six frames; only the first is out of every camera in frame 1."""
    source, tracks, candidates, detections, poses = two_players_with_a_gap()
    people = assemble_players(
        source, tracks, candidates, detections, poses,
        players_per_side=1, threshold=.25, crops=FeatureConfig(),
    )
    states: NDArray[np.uint8] = np.zeros((3, 6), np.uint8)  # observed
    states[0, 4:] = STATES.index("estimated")
    states[1] = STATES.index("no_active_ball")
    present = states != STATES.index("no_active_ball")
    positions = BallPositionObservations(
        source.camera_ids, source.size, np.full((3, 6, 2), 10.), present, states,
        np.zeros((3, 6), np.uint8), tuple(f"{camera}.mp4" for camera in source.camera_ids), "c" * 64,
    )
    store = ClipStore(tmp_path / "store", json_value(source))

    def save(node: str, value: Any, kind: type[Any], schema: str, version: int = 1) -> None:
        store.publish(node, value, ArtifactCodec(kind), schema=schema, version=version,
                      identity={"node": node}, dependencies={}, provenance={})

    save("external_ball_positions", positions, BallPositionObservations, "match_ball_positions")
    save(pose.NODE, candidates, FramePoseCandidates, pose.SCHEMA, pose.VERSION)
    save(tracking.NODE, tracks, PoseTracks, tracking.SCHEMA, tracking.VERSION)
    save(INPUT_NODE, {"people": people, "pins": {"recipe": "fixture"}}, dict, INPUT_NODE)
    return store


def test_match_results_are_summarized_from_the_store(match_store: ClipStore, tmp_path: Path) -> None:
    review = Review(match_store.index_path, tmp_path / "gallery")
    shown = {}
    for node in review.references:
        images, details = review.render(node)
        assert images and all((review.output / "images" / name).is_file() for name in images)
        shown[node] = dict(details)

    assert {item["origin"] for item in shown.values()} == {"not recorded"}
    ball = shown["external_ball_positions"]
    assert ball["cam2"] == "observed 4, estimated 2, no position 0"
    assert ball["cam0"] == "no position 6"
    candidates = shown[pose.NODE]
    assert candidates["candidates"] == "11 in 6/6 frames"
    assert candidates["cam2 detections"] == "assigned 11, insufficient_views 1"
    tracks = shown[tracking.NODE]
    assert tracks["tracks"] == "2, of which 2 selected as players"
    first, second = (tracks[f"track {track}"] for track in range(2))
    assert first.startswith("side -1; 5 observed frames, 1 predicted")
    assert second.startswith("side +1; 6 observed frames, 0 predicted")
    fixed = shown[INPUT_NODE]
    assert fixed["recipe"] == "fixture"
    assert fixed["player 0"].startswith("side -1; 5/6 frames with 3D joints")
    assert fixed["player 1"].startswith("side +1; 6/6 frames with 3D joints")


def test_track_plot_breaks_where_the_person_is_absent(
    match_store: ClipStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    review = Review(match_store.index_path, tmp_path / "gallery")
    payload, _ = review.payload(tracking.NODE)
    frames: np.ndarray = np.repeat(np.arange(6), np.diff(payload["frame_offsets"]))
    kept = ~((payload["track_ids"] == 1) & (frames == 3))
    counts = np.bincount(frames[kept], minlength=6)
    payload = {**payload, "frame_offsets": np.r_[0, np.cumsum(counts)],
               **{name: np.asarray(payload[name])[kept] for name in ("track_ids", "torso_m", "candidate_indices")}}
    lines: list[np.ndarray] = []

    def capture(path: Path, draw: Callable[[Any], None], **_: Any) -> str:
        fig, ax = plt.subplots()
        try:
            draw(ax)
            lines.extend(np.asarray(line.get_xydata()) for line in ax.lines[-2:])
        finally:
            plt.close(fig)
        return path.name

    monkeypatch.setattr("src.tennis_scene.visualization.review.match_components.save_plot", capture)
    RENDERERS[tracking.NODE][tracking.SCHEMA][1](review, tracking.NODE, "", payload)
    assert [len(line) for line in lines] == [6, 6]
    assert np.flatnonzero(np.isnan(lines[1][:, 0])).tolist() == [3]


def test_events_are_listed_in_frame_order_with_what_was_saved(v2_scene: SceneResult) -> None:
    scene = with_fixture_ball_events(v2_scene)
    value = {name: getattr(scene, name) for name in SceneResult.__dataclass_fields__}
    rows = ball_events(value)
    assert [row["frame"] for row in rows] == sorted(np.asarray(scene.ball_event_frame).tolist())
    names = scene.metadata["ball_events"]
    assert all(row["kind"] in names["classes"] and row["label"].startswith(row["kind"]) for row in rows)

    value = {
        **{name: None for name in value if name.startswith("ball_event_")},
        "ball_event_frame": np.array([7, 2]), "ball_event_kind": np.array([0, 1]),
        "ball_event_subtype": np.array([1, 0]), "ball_event_side": np.array([-1, 0]),
        "ball_event_status": np.array([0, 1]), "ball_event_frame_uncertainty": np.array([3, 0]),
        "metadata": {"ball_events": {"classes": ["shot", "bounce"], "subtypes": ["bounce", "smash"],
                                     "statuses": ["certain", "probable"]}},
    }
    assert ball_events(value) == [
        {"frame": 2, "kind": "bounce", "label": "bounce · probable"},
        {"frame": 7, "kind": "shot", "label": "shot · smash · side -1 · certain · ±3 frames"},
    ]
    assert ball_events({"ball_event_kind": None}) == []

"""The clips of a match of the standard pipeline in the form of ``inspection``.

Only the adopted scene of every clip is read, with the components it was made of. A
clip of the final test is never opened. The 3D is at the instants of the first camera,
and the pipeline has no step that repairs or leaves out a mixed left and right.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.annotation import (
    AnnotatedEvent,
    decode_annotation_events,
)
from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.tennis_scene.ball_event_schema import validate_ball_event_columns
from src.tennis_scene.ball_positions import STATES
from src.tennis_scene.camera_clock import ClipClock, ball_camera_clock
from src.tennis_scene.evaluation.match import read_match_splits
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.multiview_scene.inputs import (
    INPUT_NODE,
    FrozenInputs,
    read_payload,
)
from src.tennis_scene.pipeline.storage.scene_index import indexed_scene_path
from src.tennis_scene.pipeline.storage.scene_source import read_scene_source
from src.tennis_scene.visualization.review.store import StoreReader

from ..features.inputs import Row
from ..generate_dataset.contacts import audit_spans
from ..generate_dataset.inputs import STEP, TIME_BASE, Arrays
from ..generate_dataset.source import EXCLUDED, SPLIT_SHA
from .inspection import DOUBLES, SINGLES, Clip
from .match_cameras import meant, shown
from .players import read_views
from .teacher import between

PINNED = "match_001"
UNDECIDED = "every clip is in the test split, read as a split not decided yet"
OBSERVED = STATES.index("observed")
BODY = {
    "position": "player_position",
    "yaw": "player_yaw",
    "global_orient": "smpl_global_orient",
    "body_pose": "smpl_body_pose",
    "betas": "smpl_betas",
    "valid": "player_smpl_valid",
}
SCENE = (*BODY.values(), "ball_3d", "ball_3d_valid", "player_kp_3d", "player_kp_3d_vis")


def permitted(
    layout: MatchLayout, undecided: str | None = None
) -> dict[str, str | None]:
    """The split of every clip that may be opened. None: the match has no split.

    The pipeline puts every clip of a new match into the test split, until somebody
    decides. The file does not tell whether somebody did, so the caller has to name the
    match in ``undecided``. The frozen split of match_001 cannot be passed over.
    """
    if undecided is not None:
        if layout.match_id == PINNED or undecided != layout.match_id:
            raise ValueError(f"{layout.root}: not the undecided match {undecided}")
        found = read_match_splits(layout)[0].assignments()
        if set(found.values()) != {"test"}:
            raise ValueError(f"{layout.match_id}: somebody decided on its split")
        return dict.fromkeys(found)
    if layout.match_id != PINNED and not layout.evaluation_splits_json.exists():
        return dict.fromkeys(layout.clip_names())
    splits, digest = read_match_splits(layout)
    if layout.match_id == PINNED and digest != SPLIT_SHA:
        raise ValueError(f"{layout.root}: not the frozen split of {PINNED}")
    excluded = EXCLUDED if layout.match_id == PINNED else {}
    return {
        name: split
        for name, split in splits.assignments().items()
        if split in ("train", "val") and name not in excluded
    }


@dataclass(frozen=True)
class Reconstruction:
    """``teacher`` is a version of the FM teacher, whose play starts at the toss.

    ``undecided``: the test split of the file was read as "not decided yet".
    """

    layout: MatchLayout
    splits: Mapping[str, str | None]
    scenes: Mapping[str, Row]  # reference to the scene index of every clip
    teacher: Path | None = None
    undecided: bool = False

    @classmethod
    def open(
        cls,
        directory: Path,
        teacher: Path | None = None,
        undecided: str | None = None,
    ) -> Reconstruction:
        layout = MatchLayout(directory.resolve(strict=True))
        manifest = json.loads(layout.manifest_json.read_bytes())
        scenes = {layout.clip_name(r["clip_id"]): r["scene"] for r in manifest["clips"]}
        splits = permitted(layout, undecided)
        if undecided is not None:
            print(f"{undecided}: {UNDECIDED}", flush=True)
        return cls(layout, splits, scenes, teacher, undecided is not None)

    @property
    def names(self) -> list[str]:
        return [f"{self.layout.match_id}-{name}" for name in self.splits]

    @property
    def label(self) -> str:
        digest: str = file_sha256(self.layout.manifest_json)
        return f"{self.layout.match_id}-{digest[:8]}"

    def store(self, name: str) -> StoreReader:
        """The adopted scene of a clip that may be opened."""
        clip = name.removeprefix(f"{self.layout.match_id}-")
        if clip not in self.splits:
            raise ValueError(f"Forbidden clip: {name}")
        if clip not in self.scenes:
            raise ValueError(f"{name}: no scene in the manifest of the match")
        root = self.layout.clip_scene_dir(clip)
        index = FileRef.from_manifest(self.layout.root, self.scenes[clip], within=root)
        return StoreReader(index.verify())

    def read(self, name: str) -> Clip:
        clip = name.removeprefix(f"{self.layout.match_id}-")
        store = self.store(name)
        root = store.root
        source = read_scene_source(store.root, store.source)
        if source.fps != TIME_BASE / STEP:
            raise ValueError(f"{name}: {source.fps} frames per second")
        for video in source.videos:
            FileRef(video.path, video.sha256).verify()
        metadata = assembled(store)
        with np.load(indexed_scene_path(store.index_path), allow_pickle=False) as data:
            scene = {key: data[key] for key in SCENE}
        inputs = read_payload(store, INPUT_NODE, INPUT_NODE, 1, FrozenInputs)
        skeleton, trajectory = inputs.people.skeleton, inputs.ball.trajectory
        if not (
            np.array_equal(skeleton.positions, scene["player_kp_3d"])
            and np.array_equal(skeleton.valid, scene["player_kp_3d_vis"])
            and np.array_equal(trajectory.positions, scene["ball_3d"])
            and np.array_equal(trajectory.valid, scene["ball_3d_valid"])
        ):
            raise ValueError(f"{name}: the scene is not made of its saved inputs")
        if inputs.alignment.geometry is None:
            raise ValueError(f"{name}: no cameras")
        cameras = inputs.alignment.geometry.cameras
        order, who = seats(
            inputs.people.sides,
            skeleton.positions[..., 0],
            skeleton.valid,
            float(cameras[0].center[1]),
        )
        saved = ball_camera_clock(store.descriptor("scene_assembly"))
        clock = clocks(
            positions(
                None if saved is None else ClipClock(saved),
                source.num_frames,
                len(cameras),
            )
        )
        detected, guessed = annotated_ball(store)
        events = labels(store, source.num_frames)
        points, starts = self.points(clip, events)
        people = inputs.people
        store.assert_unchanged()
        return Clip(
            name,
            self.splits[clip],
            who,
            cameras,
            source,
            (read_views(root, source, cameras)[0],),
            dict(
                rows=people.source_rows[order],
                joints=skeleton.positions[order],
                joint_valid=skeleton.valid[order],
                inliers=skeleton.inliers[order],
                reprojection_px=skeleton.reprojection_px[order],
                uv=people.raw.uv_px[:, :, order],
                confidence=people.raw.confidence[:, :, order],
                observed=people.raw.observed[:, :, order],
            ),
            ball_arrays(scene, trajectory.inliers, trajectory.reprojection_px, clock),
            detected,
            guessed,
            marks(events),
            points,
            starts,
            dict(
                {key: scene[column][order] for key, column in BODY.items()},
                scale=scales(metadata)[order],
            ),
        )

    def points(
        self, clip: str, events: Sequence[AnnotatedEvent]
    ) -> tuple[list[Row], Literal["release", "serve"]]:
        """Without a teacher the toss is not known, and play starts at the serve."""
        if self.teacher is None:
            return from_serves(clip, events), "serve"
        manifest = json.loads((self.teacher / "manifest.json").read_bytes())
        (row,) = (
            r
            for r in manifest["examples"]
            if (r["clip"], r["camera"]) == (clip, "cam0")
        )
        path = FileRef(self.teacher / row["file"], row["sha256"]).verify()
        with np.load(path, allow_pickle=False) as data:
            spans = data["ball_intervals"].tolist()
        return played(clip, spans), "release"


def played(clip: str, spans: Iterable[tuple[int, int]]) -> list[Row]:
    return [
        dict(clip=clip, release=dict(frame=start), end_frame=end)
        for start, end in spans
    ]


def from_serves(clip: str, events: Sequence[AnnotatedEvent]) -> list[Row]:
    """The points of a clip whose tosses are not known."""
    if not any(e.in_point for e in events):
        return []
    return played(
        clip, [(run.first.frame, run.end) for run in audit_spans(tuple(events))]
    )


def marks(events: Sequence[AnnotatedEvent]) -> list[Row]:
    return [dict(frame=e.frame, kind=e.kind, in_point=e.in_point) for e in events]


def seats(
    sides: Sequence[int],
    x: NDArray[np.floating],
    valid: NDArray[np.bool_],
    camera_y: float,
) -> tuple[NDArray[np.int64], tuple[str, ...]]:
    """Order and keys of the players. ``sides`` are the signs of Y, and ``x`` and
    ``valid`` [player, frame, joint]. The left of a side is that of the first camera.
    One player of a side has no letter, whatever the other side has."""
    near = 1 if camera_y > 0 else -1
    middle = [float(np.median(a[v])) for a, v in zip(x, valid, strict=True)]
    order = sorted(
        range(len(sides)), key=lambda p: (sides[p] != near, -near * middle[p])
    )
    counts = [list(sides).count(side) for side in (near, -near)]
    if sum(counts) != len(sides) or not {*counts} <= {1, 2}:
        raise ValueError(f"Expected one or two players per side, got {sorted(sides)}")
    who = {1: (SINGLES[:1], SINGLES[1:]), 2: (DOUBLES[:2], DOUBLES[2:])}
    return np.array(order, np.int64), who[counts[0]][0] + who[counts[1]][1]


def positions(clock: ClipClock | None, frames: int, views: int) -> NDArray[np.float64]:
    """[view, frame] The own frame of every view at the instants of the first camera.

    NaN is outside of the video. A scene made before the clocks pairs equal frame numbers.
    """
    if clock is None:
        return np.tile(np.arange(frames, dtype=np.float64), (views, 1))
    result: NDArray[np.float64] = clock.frame_positions()
    if result.shape != (views, frames):
        raise ValueError(f"Unexpected camera clock: {result.shape}")
    return result


def extended(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """One frame per frame before the first and after the last known value."""
    known = np.flatnonzero(np.isfinite(values))
    if not len(known) or len(known) != known[-1] - known[0] + 1:
        raise ValueError("Expected one stretch of known instants")
    index = np.arange(len(values))
    inside = index.clip(known[0], known[-1])
    result: NDArray[np.float64] = values[inside] + (index - inside)
    return result


def clocks(
    own: NDArray[np.float64], repeats: Sequence[Sequence[int]] | None = None
) -> NDArray[np.float64]:
    """[view, view, frame] as in the versions of ``ball3d``: the frame of the second
    view when the first one shows a frame. Only pairs with the first camera are known.

    ``repeats`` are the own frames of each view that repeat a picture, which the clocks
    behind ``own`` do not know (``match_cameras``).
    """
    views, count = own.shape
    frames: NDArray[np.float64] = np.arange(count, dtype=np.float64)
    result = np.full((views, views, count), np.nan)
    for v in range(views):
        again = () if repeats is None else repeats[v]
        time = extended(own[v])
        result[0, v] = shown(time, again)
        there = meant(np.arange(count), again)
        inside = (there >= time[0]) & (there <= time[-1])
        back = np.where(inside, np.interp(there, time, frames), np.nan)
        result[v, 0] = extended(back)
    return result


def ball_arrays(
    scene: Arrays,
    used: NDArray[np.bool_],
    error: NDArray[np.float32],
    clock: NDArray[np.float64],
) -> Arrays:
    """The keys and axes of the versions of ``ball3d``."""
    rows = [
        between(scene["ball_3d"], time, scene["ball_3d_valid"]) for time in clock[:, 0]
    ]
    return dict(
        ball_3d=np.stack([xyz for xyz, _ in rows]),
        valid=np.stack([valid for _, valid in rows]),
        used=used[None],
        reprojection_px=error[None],
        view_frame=clock,
    )


def annotated_ball(
    store: StoreReader,
) -> tuple[tuple[NDArray[np.floating], ...], tuple[NDArray[np.bool_], ...]]:
    """The 2D in the own frames, and where the annotator did not see the ball."""
    ball, descriptor = store.payload("external_ball_positions")
    if descriptor["output_schema"] != "match_ball_positions":
        raise ValueError(f"Unexpected ball: {descriptor['output_schema']}")
    present, status = ball["position_present"], ball["status"]
    uv = np.where(present[..., None], ball["uv_px"], np.nan)
    return tuple(uv), tuple(present & (status != OBSERVED))


def assembled(store: StoreReader) -> Row:
    """What the adopted scene says about itself."""
    archive = indexed_scene_path(store.index_path)
    result: Row = json.loads(archive.with_suffix(".metadata.json").read_bytes())
    return result


def labels(store: StoreReader, frames: int) -> tuple[AnnotatedEvent, ...]:
    """The annotated events of the adopted scene."""
    metadata = assembled(store)
    with np.load(indexed_scene_path(store.index_path), allow_pickle=False) as data:
        columns = {k: data[k] for k in data.files if k.startswith("ball_event_")}
    evidence = store.descriptor("event_detection")["payload"]["event_evidence"]
    version = metadata["scene_schema_version"]
    validate_ball_event_columns(metadata, frames, columns, version=version)
    events: tuple[AnnotatedEvent, ...] = decode_annotation_events(
        columns, metadata["ball_events"], evidence, frames
    )
    return events


def scales(metadata: Row) -> NDArray[np.float32]:
    players = metadata["body_placement"]["players"]
    rows = [players[str(track)]["scale"] for track in metadata["track_ids"]]
    return np.array(rows, np.float32)

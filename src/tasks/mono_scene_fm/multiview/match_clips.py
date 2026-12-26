"""The clips of a match of the standard pipeline as the players stage reads them.

The pipeline keeps every detection above its own confidence, and a skeleton of each, also
of those it did not choose. Its choice, its 3D and its bodies are not read here. Cameras
and clock are those that the adopted scene pins.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.annotation import AnnotatedEvent
from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.tennis_scene.camera_clock import ClipClock
from src.tennis_scene.multiview_scene.inputs import INPUT_NODE, read_payload
from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    require_alignment,
)
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.imports.external_ball_geometry import (
    SHARED_ALIGNMENT_NODE,
)
from src.tennis_scene.pipeline.storage.scene_source import read_scene_source
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import load_json

from ..features.inputs import Row
from .handedness import VIEWS
from .inspect_match import (
    UNDECIDED,
    Reconstruction,
    annotated_ball,
    clocks,
    labels,
    positions,
)
from .match_cameras import MatchCameras, Motion
from .players import Views, read_views
from .source import FPS, SIZE

POSES_VERSION = "match-poses-v1"


@dataclass(frozen=True)
class MatchClip:
    """``clock`` [base, view, frame]: as ``view_frame`` in the versions of ``ball3d``.

    ``start`` is the frame of each recording at frame 0 of the clip. ``per_side`` are
    the players at y < 0 and y > 0. ``pictures`` holds the detections in the pixels of
    the videos, ``views`` in those of its cameras, and ``motion`` leads from one to the
    other.
    """

    name: str
    views: Views
    pictures: Views
    motion: Motion
    clock: NDArray[np.float64]
    start: tuple[int, ...]
    per_side: tuple[int, int]
    observations_sha256: str

    @property
    def view_frame(self) -> NDArray[np.float64]:
        """[view, frame]: position in each view at every frame of cam0."""
        result: NDArray[np.float64] = self.clock[0]
        return result


class PoseFiles:
    """Skeletons that another pose model read in all the stored detections."""

    def __init__(self, directory: Path, match_sha256: str) -> None:
        manifest = directory / "manifest.json"
        self.directory, self.sha256 = directory, file_sha256(manifest)
        self.record: dict[str, Any] = FileRef(manifest, self.sha256).read_json()
        if (self.record["version"], self.record["videos_sha256"]) != (
            POSES_VERSION,
            match_sha256,
        ):
            raise ValueError(f"{directory}: expected {POSES_VERSION} of this match")
        self.rows = {row["clip"]: row for row in self.record["clips"]}

    def put(self, name: str, views: Views, observations_sha256: str) -> Views:
        """``views`` with these skeletons in place of the stored ones."""
        row = self.rows[name]
        if row["observations_sha256"] != observations_sha256:
            raise ValueError(f"{name}: skeletons of other detections")
        path = FileRef(self.directory / f"{name}.npz", row["sha256"]).verify()
        with np.load(path, allow_pickle=False) as data:
            poses = tuple(
                replace(
                    pose,
                    keypoints=data[pose.camera_id],
                    model_identity=self.record["model_identity"],
                    preprocessing_identity=self.record["preprocessing_identity"],
                )
                for pose in views.poses
            )
        return replace(views, poses=poses)


class MatchClips:
    """Every clip of the match that may be opened. ``sha256`` is that of its manifest.

    ``undecided`` as in :func:`permitted`. ``split`` tells the outputs about it.
    ``cameras`` is a file of ``match_cameras``, in place of the cameras of the scenes.
    ``media`` is a match that holds the same videos, for a build kept without them.
    """

    def __init__(
        self,
        directory: Path,
        poses: Path | None = None,
        undecided: str | None = None,
        cameras: Path | None = None,
        media: Path | None = None,
    ) -> None:
        self.match = Reconstruction.open(directory, undecided=undecided)
        self.match_id: str = self.match.layout.match_id
        self.names: tuple[str, ...] = tuple(self.match.names)
        self.split = UNDECIDED if self.match.undecided else "as in splits.json"
        self.sha256 = file_sha256(self.match.layout.manifest_json)
        self.poses = None if poses is None else PoseFiles(poses, self.sha256)
        self.held = None if cameras is None else MatchCameras(cameras, self.match_id)
        self.media = None if media is None else media.resolve(strict=True)

    def provenance(self) -> Row:
        """What two stages of one match have to share."""
        return dict(
            match=self.match_id,
            videos_sha256=self.sha256,
            split=self.split,
            poses_sha256=None if self.poses is None else self.poses.sha256,
            cameras_sha256=None if self.held is None else self.held.sha256,
        )

    def same(self, directory: Path) -> None:
        """Another stage has to have read the same build, skeletons and cameras."""
        record = load_json(directory / "manifest.json")
        if other := [k for k, v in self.provenance().items() if record.get(k) != v]:
            raise ValueError(f"{directory}: made with other {other}")

    def select(self, names: Sequence[str] | None) -> list[str]:
        """All of them, or those asked for by their full name (match_007-clip_000)."""
        if unknown := set(names or ()) - set(self.names):
            raise ValueError(f"No such clip, or not to be opened: {sorted(unknown)}")
        return list(names or self.names)

    def store(self, name: str) -> StoreReader:
        """What the pipeline saved of a clip, at least its people."""
        result: StoreReader = self.match.store(name)
        return result

    def source(self, name: str) -> ClipSource:
        return self._source(name, self.store(name))

    def verify(self, names: Iterable[str]) -> None:
        for name in names:
            for video in self.source(name).videos:
                FileRef(video.path, video.sha256).verify()

    def read(self, name: str) -> MatchClip:
        store = self.store(name)
        source = self._source(name, store)
        cameras, clock, per_side = _pinned(store)
        views, digest = read_views(store.root, source, cameras)
        store.assert_unchanged()
        require_every_detection(name, views)
        if self.poses is not None:
            views = self.poses.put(name, views, digest)
        timing = clock.document["timing"]["cameras"]
        start = tuple(int(camera["source_frame_start"]) for camera in timing)
        pictures, motion = views, Motion.none(cameras, source.num_frames)
        repeats: tuple[tuple[int, ...], ...] = ((),) * len(cameras)
        if self.held is not None:
            views, motion = self.held.held(name.split("-", 1)[1], pictures)
            file = self.match.layout.camera_clock_json
            clock, repeats = self.held.timed(clock, file, start)
        own = positions(clock, source.num_frames, len(cameras))
        time = clocks(own, repeats)
        return MatchClip(name, views, pictures, motion, time, start, per_side, digest)

    def ball(self, clip: MatchClip) -> NDArray[np.float64]:
        """[view, own frame, 2] on the cameras of ``views``. NaN where nobody saw it."""
        seen = self.seen_ball(clip.name)
        view, frame = np.indices(seen.shape[:2]).reshape(2, -1)
        held = clip.motion.held(view, frame, seen.reshape(-1, 2).astype(np.float64))
        return held.reshape(seen.shape)

    def seen_ball(self, name: str) -> NDArray[np.float64]:
        """[view, own frame, 2] in the pictures. NaN where nobody saw it."""
        uv, guessed = self.annotated(name)
        seen: NDArray[np.float64] = np.where(
            np.stack(guessed)[..., None], np.nan, np.stack(uv)
        )
        return seen

    def annotated(
        self, name: str
    ) -> tuple[tuple[NDArray[np.floating], ...], tuple[NDArray[np.bool_], ...]]:
        """The ball in the pictures of every view, and where the annotator guessed."""
        ball: tuple[tuple[NDArray[np.floating], ...], tuple[NDArray[np.bool_], ...]] = (
            annotated_ball(self.store(name))
        )
        return ball

    def events(self, name: str) -> tuple[AnnotatedEvent, ...]:
        store = self.store(name)
        result: tuple[AnnotatedEvent, ...] = labels(
            store, self._source(name, store).num_frames
        )
        return result

    def cameras(self, name: str) -> tuple[PinholeCamera, ...]:
        """Those of ``read``."""
        cameras: tuple[PinholeCamera, ...] = (
            _pinned(self.store(name))[0] if self.held is None else self.held.cameras
        )
        return cameras

    def motion(self, name: str, frames: int) -> Motion:
        """That of ``read``, for a clip of so many frames."""
        if self.held is None:
            return Motion.none(self.cameras(name), frames)
        return self.held.motion(name.split("-", 1)[1], frames)

    def split_of(self, name: str) -> str | None:
        """None: nobody has decided on it."""
        split: str | None = self.match.splits[name.split("-", 1)[1]]
        return split

    def _source(self, name: str, store: StoreReader) -> ClipSource:
        """The rules need three cameras or more, of one size and speed."""
        source: ClipSource = read_scene_source(store.root, store.source)
        count = len(source.camera_ids)
        ids = tuple(f"cam{i}" for i in range(count))
        if count < VIEWS or (source.camera_ids, source.size, source.fps) != (
            ids,
            SIZE,
            FPS,
        ):
            raise ValueError(
                f"{name}: expected cam0 to cam{VIEWS - 1} or more, {SIZE} and "
                f"{FPS:.3f} frames per second, "
                f"found {source.camera_ids}, {source.size} and {source.fps:.3f}"
            )
        if self.media is None:
            return source
        root = self.match.layout.root
        videos = tuple(
            replace(video, path=self.media / video.path.relative_to(root))
            for video in source.videos
        )
        return replace(source, videos=videos)


def require_every_detection(name: str, views: Views) -> None:
    """The skeletons belong to the detections, and none of these was left out."""
    for video, found, pose in zip(
        views.source.videos, views.detections, views.poses, strict=True
    ):
        rows = require_alignment(video, found, pose)
        if not np.array_equal(rows, np.arange(len(rows))):
            raise ValueError(f"{name} {video.camera_id}: detections were left out")


def side_counts(document: Any) -> tuple[int, int]:
    """Players at y < 0 and y > 0. A match names one number if they are equal."""
    counts = document if isinstance(document, list) else [document, document]
    if len(counts) != 2 or any(type(n) is not int or n not in (1, 2) for n in counts):
        raise ValueError(f"Unknown number of players per side: {document}")
    return counts[0], counts[1]


def _pinned(
    store: StoreReader,
) -> tuple[tuple[PinholeCamera, ...], ClipClock, tuple[int, int]]:
    """The cameras and the clock of the 3D ball and players, and the players per side."""
    clip = store.source["clip_id"]
    pins = store.descriptor(INPUT_NODE)["identity"]["pins"]
    used = {SHARED_ALIGNMENT_NODE: pins["alignment"], **pins["observations"]}
    if changed := [n for n, ref in used.items() if store.references[n] != ref]:
        raise ValueError(f"{clip}: the scene was made with other {changed}")
    saved = pins["external_ball"].get("camera_clock")
    # An unaccepted clock pairs equal frame numbers. The views would then disagree by
    # the motion of up to some frames, and nothing later would notice.
    if saved is None or not ClipClock(saved).applied:
        raise ValueError(f"{clip}: the match has no accepted clock of its cameras")
    geometry = read_payload(
        store, SHARED_ALIGNMENT_NODE, "aligned_cameras", 1, CameraAlignmentOutput
    ).geometry
    if geometry is None:
        raise ValueError(f"{clip}: no cameras")
    return geometry.cameras, ClipClock(saved), side_counts(pins["players_per_side"])


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--match", type=Path, required=True)
    parser.add_argument(
        "--undecided-split",
        metavar="MATCH",
        help="name the match if nobody has decided on its split yet",
    )
    parser.add_argument(
        "--media", type=Path, help="match with the videos, if --match was kept without"
    )
    parser.add_argument("--poses", type=Path, help="from match_poses all")
    parser.add_argument("--cameras", type=Path, help="from match_cameras")
    parser.add_argument("--clip", action="append", help="only these clips")


def from_arguments(args: argparse.Namespace) -> MatchClips:
    from . import recorded_clips

    if (args.match / recorded_clips.RECORD).is_file():
        if args.media is None or args.poses is not None:
            raise ValueError(f"{args.match}: needs --media, and no --poses")
        return recorded_clips.RecordedClips(
            args.match, args.media, args.undecided_split, args.cameras
        )
    return MatchClips(
        args.match, args.poses, args.undecided_split, args.cameras, args.media
    )

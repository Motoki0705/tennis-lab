"""Clips that no match build holds, for the same stages as those of ``match_clips``.

The clips of match_006 that nobody had annotated at first come in this way: their videos
have the lens-free cameras of the ones before, so that nothing has to be solved again. A
record names the videos, the cameras, the clocks and the annotated balls. ``people
observe --clips`` puts the detections beside it, and every later stage reads both.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.annotation import AnnotatedEvent
from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.match_pipeline.ai_annotation import read_document
from src.tennis_scene.match_pipeline.annotation_import import ImportedClip
from src.tennis_scene.pipeline.contracts import ClipSource, SourceVideo
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import load_json, save_json

from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from .inspect_match import UNDECIDED
from .match_cameras import MatchCameras, Motion
from .match_clips import MatchClip, MatchClips, require_every_detection, side_counts
from .players import read_views
from .rectify import Calibration
from .solve import Clock, times
from .source import CAMERAS, FPS, SIZE

VERSION = "recorded-clips-v1"
RECORD = "clips.json"
OBSERVATIONS = "observations"  # one store per clip, from people observe


class RecordedClips(MatchClips):
    """``media`` is the match with the videos. ``undecided`` has to name the match,
    because nobody has decided on the split of these clips.
    """

    def __init__(
        self,
        directory: Path,
        media: Path,
        undecided: str | None,
        cameras: Path | None = None,
    ) -> None:
        self.directory = directory.resolve(strict=True)
        self.sha256 = file_sha256(directory / RECORD)
        record: Row = FileRef(directory / RECORD, self.sha256).read_json()
        if record["version"] != VERSION:
            raise ValueError(f"{directory}: expected {VERSION}")
        if undecided != record["match"]:
            raise ValueError(f"{directory}: nobody has decided on the split")
        self.match_id, self.split = record["match"], UNDECIDED
        self.media, self.poses = media.resolve(strict=True), None
        self.per_side = side_counts(record["per_side"])
        self.rows: dict[str, Row] = {
            f"{self.match_id}-{row['clip']}": row for row in record["clips"]
        }
        self.names = tuple(self.rows)
        self.filmed = tuple(
            PinholeCamera(c["camera_id"], *(np.array(c[k], np.float64) for k in "KRt"))
            for c in record["cameras"]
        )
        self.clocks = tuple(Clock(**line) for line in record["clocks"])
        self.held = None if cameras is None else MatchCameras(cameras, self.match_id)
        if self.held is not None and self.held.clock is not None:
            raise ValueError(f"{cameras}: the clocks are those of the record")

    def source(self, name: str) -> ClipSource:
        row = self.rows[name]
        return ClipSource(
            name,
            tuple(
                SourceVideo(
                    camera.camera_id,
                    self.media / video["path"],
                    video["sha256"],
                    row["frames"],
                    FPS,
                    *SIZE,
                )
                for camera, video in zip(self.filmed, row["videos"], strict=True)
            ),
        )

    def store(self, name: str) -> StoreReader:
        return StoreReader(self.directory / OBSERVATIONS / name / "scene.json")

    def cameras(self, name: str) -> tuple[PinholeCamera, ...]:
        return self.filmed if self.held is None else self.held.cameras

    def split_of(self, name: str) -> str | None:
        return None

    def read(self, name: str) -> MatchClip:
        row, source = self.rows[name], self.source(name)
        store = self.store(name)
        pictures, digest = read_views(store.root, source, self.filmed)
        store.assert_unchanged()
        require_every_detection(name, pictures)
        views, motion = pictures, Motion.none(self.filmed, row["frames"])
        if self.held is not None:
            views, motion = self.held.held(row["clip"], pictures)
        start = tuple(video["start"] for video in row["videos"])
        clock = np.stack(
            [
                times(self.clocks, start, row["frames"], base)
                for base in range(len(start))
            ]
        )
        return MatchClip(
            name, views, pictures, motion, clock, start, self.per_side, digest
        )

    def annotation(self, name: str) -> ImportedClip:
        row = self.rows[name]
        return imported(
            FileRef(self.directory / row["ball"], row["ball_sha256"]).verify()
        )

    def annotated(
        self, name: str
    ) -> tuple[tuple[NDArray[np.floating], ...], tuple[NDArray[np.bool_], ...]]:
        return annotated_ball(self.annotation(name), self.rows[name]["frames"])

    def events(self, name: str) -> tuple[AnnotatedEvent, ...]:
        rows = self.annotation(name).annotation.events
        return tuple(
            AnnotatedEvent(
                source_event_id=e.id,
                frame=e.frame,
                kind=e.kind,
                subtype=e.subtype,
                status=e.status,
                frame_uncertainty=e.frame_uncertainty,
                court_side=None,
                adopted=True,
                in_point=e.in_point,
                excluded_reason=None,
                evidence={},
            )
            for e in sorted(rows, key=lambda e: e.frame)
        )


def imported(path: Path) -> ImportedClip:
    result: ImportedClip = read_document(path.read_bytes(), ImportedClip, path.name)
    return result


def annotated_ball(
    clip: ImportedClip, frames: int
) -> tuple[tuple[NDArray[np.floating], ...], tuple[NDArray[np.bool_], ...]]:
    """As ``annotated`` of the clips of a match."""
    uv: NDArray[np.float64] = np.full((len(CAMERAS), frames, 2), np.nan)
    guessed: NDArray[np.bool_] = np.zeros((len(CAMERAS), frames), np.bool_)
    if set(clip.annotation.ball) != set(CAMERAS):
        raise ValueError(f"{clip.clip}: expected the ball in {CAMERAS}")
    for v, camera in enumerate(CAMERAS):
        rows = clip.annotation.ball[camera]
        if [row.frame for row in rows] != list(range(frames)):
            raise ValueError(f"{clip.clip} {camera}: expected every frame once")
        for row in rows:
            if row.xy is not None:
                uv[v, row.frame] = row.xy
                guessed[v, row.frame] = row.state != "observed"
            elif row.state == "observed":
                raise ValueError(f"{clip.clip} {camera}: no position")
    return tuple(uv), tuple(guessed)


def record(
    match: Path,
    names: Sequence[str],
    calibration: Path,
    recording: str,
    balls: Path,
    per_side: int,
    output: Path,
) -> None:
    """``calibration`` is a version of ``ball3d``, whose lens-free cameras the exported
    videos of ``match`` have to show. ``recording`` is its name for this match."""
    layout = MatchLayout(match.resolve(strict=True))
    cameras = Calibration.read(calibration).views(recording)
    clocks = load_json(calibration / "calibration.json")[recording]
    rows = []
    with publish(output) as pending:
        (pending / "balls").mkdir()
        for name in names:
            clip: dict[str, Any] = load_json(layout.clip_json(name))
            views = {row["camera_id"]: row for row in clip["cameras"]}
            if tuple(views) != CAMERAS or (clip["width"], clip["height"]) != SIZE:
                raise ValueError(f"{name}: unexpected videos")
            for camera in cameras:
                free = views[camera.camera_id].get("lens_free")
                truth = (camera.intrinsic, camera.rotation, camera.translation)
                if free is None or any(
                    np.abs(np.array(free[k]) - value).max() > 1e-9
                    for k, value in zip("KRt", truth, strict=True)
                ):
                    raise ValueError(f"{name}: videos of other cameras")
            annotation = imported(balls / f"{name}.json")
            annotated_ball(annotation, clip["num_frames"])
            videos = []
            for c in CAMERAS:
                path = layout.clip_video(name, c)
                digest = file_sha256(path)
                if annotation.media_sha256[c] != digest:
                    raise ValueError(f"{name} {c}: the ball belongs to other videos")
                videos.append(
                    dict(
                        path=layout.relative(path),
                        sha256=digest,
                        start=views[c]["source_frame_start"],
                    )
                )
            ball = f"balls/{name}.json"
            (pending / ball).write_bytes((balls / f"{name}.json").read_bytes())
            rows.append(
                dict(
                    clip=name,
                    frames=clip["num_frames"],
                    videos=videos,
                    ball=ball,
                    ball_sha256=file_sha256(pending / ball),
                )
            )
        save_json(
            dict(
                version=VERSION,
                match=layout.match_id,
                per_side=per_side,
                cameras=[
                    dict(
                        camera_id=c.camera_id,
                        K=c.intrinsic.tolist(),
                        R=c.rotation.tolist(),
                        t=c.translation.tolist(),
                    )
                    for c in cameras
                ],
                clocks=[asdict(Clock(**clocks[c]["clock"])) for c in CAMERAS],
                source=dict(
                    recording=recording,
                    calibration_sha256=file_sha256(calibration / "manifest.json"),
                    code_sha256=file_sha256(Path(__file__)),
                ),
                clips=rows,
            ),
            pending / RECORD,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", type=Path, required=True, help="with the videos")
    parser.add_argument("--clip", action="append", required=True, help="clip_NNN")
    parser.add_argument("--calibration", type=Path, required=True, help="of ball3d")
    parser.add_argument("--recording", required=True, help="its name for the match")
    parser.add_argument("--balls", type=Path, required=True, help="CLIP.json each")
    parser.add_argument("--players-per-side", type=int, choices=(1, 2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    record(
        args.match,
        args.clip,
        args.calibration,
        args.recording,
        args.balls,
        args.players_per_side,
        args.output,
    )


if __name__ == "__main__":
    main()

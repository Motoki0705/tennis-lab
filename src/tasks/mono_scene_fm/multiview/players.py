"""CPU stage: which detection is which player, and their 3D joints on cam0's clock.

The three cameras are offset by fractions of a frame. The first pass pairs the
nearest whole frames and only decides the identities. The second pass interpolates
each player's own 2D joints to the instant of cam0 and triangulates again with the
same functions. A missing detection is never bridged.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from src.tasks.person_tracking.features import FeatureConfig, pose_boxes
from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.tennis_scene.multiview_pose.inputs import PoseInputs
from src.tennis_scene.multiview_pose.reconstruct import reconstruct
from src.tennis_scene.multiview_scene.inputs import (
    PlayerInputs,
    assemble_players,
    read_payload,
)
from src.tennis_scene.multiview_tracking.reassignment import ReprojectionViews
from src.tennis_scene.multiview_tracking.schema import TrackingConfig
from src.tennis_scene.multiview_tracking.tracking import track
from src.tennis_scene.pipeline.components.body.body_view_selection import (
    BodySelection,
    BodyViewSelectionInput,
    BodyViewSelectionModule,
    BodyViewSelectionOutput,
)
from src.tennis_scene.pipeline.components.body.types import BodyRecoveryRequest
from src.tennis_scene.pipeline.components.court.camera_alignment import (
    CameraAlignmentOutput,
)
from src.tennis_scene.pipeline.components.court.camera_geometry import (
    CameraGeometryResult,
)
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
)
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.observation_types import (
    ObjectObservations,
    group_observations,
)
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import save_json

from ..generate_dataset.dataset import publish
from .people import Videos
from .source import CAMERAS, FPS

PLAYERS = 2  # 0: -Y side, 1: +Y side
THRESHOLD = 0.15  # joint visibility of the standard reconstruction
CROPS = FeatureConfig(bbox_enlarge=1.2)
MAX_FRAMES = 2048
Rows: TypeAlias = NDArray[np.int64]


@dataclass(frozen=True)
class Views:
    """Detector rows of one clip. Every view keeps its own frame axis."""

    source: ClipSource
    cameras: tuple[PinholeCamera, ...]
    detections: tuple[PersonDetectionOutput, ...]
    poses: tuple[PersonPoseFeaturesOutput, ...]


@dataclass(frozen=True)
class Tracked:
    """``people`` is on cam0's clock, ``rows`` [player,view,frame] on each view's own."""

    people: PlayerInputs
    rows: Rows


def read_views(
    store: Path, source: ClipSource, cameras: tuple[PinholeCamera, ...]
) -> tuple[Views, str]:
    index = store / "scene.json"
    reader = StoreReader(index)
    recorded = {v["camera_id"]: v["sha256"] for v in reader.source["videos"]}
    if recorded != {v.camera_id: v.sha256 for v in source.videos}:
        raise ValueError(f"{source.clip_id}: observations of other videos")
    detections, poses = [], []
    for camera in source.camera_ids:
        detections.append(
            read_payload(
                reader,
                f"person_detection/{camera}",
                "person_detections",
                2,
                PersonDetectionOutput,
            )
        )
        poses.append(
            read_payload(
                reader,
                f"person_pose_features/{camera}",
                "person_pose_features",
                2,
                PersonPoseFeaturesOutput,
            )
        )
    return Views(source, cameras, tuple(detections), tuple(poses)), file_sha256(index)


def whole_shifts(view_frame: NDArray[np.float64]) -> Rows:
    """``view_frame`` [view,frame]: position in each view at every frame of cam0."""
    delta = view_frame - np.arange(view_frame.shape[1])
    shift: Rows = np.rint(np.median(delta, axis=1)).astype(np.int64)
    if np.abs(delta - shift[:, None]).max() > 0.75:
        raise ValueError("The views drift by more than one frame within the clip")
    return shift


def tracked(
    source: ClipSource,
    cameras: tuple[PinholeCamera, ...],
    detections: tuple[PersonDetectionOutput, ...],
    poses: tuple[PersonPoseFeaturesOutput, ...],
) -> PlayerInputs:
    """The 3D candidates, tracking and selection of match_001, one player per side."""
    candidates = reconstruct(PoseInputs(source, cameras, detections, poses))
    tracks = track(
        candidates,
        fps=FPS,
        config=TrackingConfig(players_per_side=1),
        views=ReprojectionViews(
            cameras,
            tuple(d.boxes_xyxy for d in detections),
            tuple(p.keypoints for p in poses),
            poses[0].model_identity,
        ),
    )
    people = assemble_players(
        source,
        tracks,
        candidates,
        detections,
        poses,
        players_per_side=1,
        threshold=THRESHOLD,
        crops=CROPS,
    )
    if sorted(people.sides) != [-1, 1]:
        raise ValueError(f"{source.clip_id}: expected one player per side")
    return people


def player_order(people: PlayerInputs) -> list[int]:
    return [people.sides.index(-1), people.sides.index(1)]


def _table(
    template: PersonPoseFeaturesOutput,
    offsets: Rows,
    boxes: NDArray[np.float32],
    confidence: NDArray[np.float32],
    keypoints: NDArray[np.float32],
) -> tuple[PersonDetectionOutput, PersonPoseFeaturesOutput]:
    rows: Rows = np.arange(len(boxes), dtype=np.int64)
    camera = template.camera_id
    return (
        PersonDetectionOutput(camera, offsets, boxes, confidence, rows),
        PersonPoseFeaturesOutput(
            camera,
            offsets,
            rows,
            keypoints,
            template.model_identity,
            template.preprocessing_identity,
        ),
    )


def identify(views: Views, view_frame: NDArray[np.float64]) -> Rows:
    """First pass. Returns detector rows [player,view,own frame], -1 when absent."""
    frames = views.source.num_frames
    shift = whole_shifts(view_frame)
    tables, starts = [], []
    for s, detection, pose in zip(shift, views.detections, views.poses, strict=True):
        own = np.clip(np.arange(frames + 1) + s, 0, frames)
        offsets = detection.frame_offsets[own]
        use = slice(int(offsets[0]), int(offsets[-1]))
        starts.append(use.start)
        tables.append(
            _table(
                pose,
                offsets - offsets[0],
                detection.boxes_xyxy[use],
                detection.confidence[use],
                pose.keypoints[use],
            )
        )
    detections, poses = zip(*tables, strict=True)
    people = tracked(views.source, views.cameras, detections, poses)
    result: Rows = np.full((PLAYERS, len(shift), frames), -1, np.int64)
    for player, index in enumerate(player_order(people)):
        for v, start in enumerate(starts):
            t = np.flatnonzero(people.source_rows[index, v] >= 0)
            result[player, v, t + shift[v]] = people.source_rows[index, v, t] + start
    return result


def at_instants(
    rows: Rows, values: NDArray[np.float32], time: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Linear between two neighbouring frames of one player. No other gap is crossed."""
    low = np.floor(time).astype(np.int64)
    high = np.ceil(time).astype(np.int64)
    valid = (low >= 0) & (high < len(rows))
    a, b = (rows[np.clip(i, 0, len(rows) - 1)] for i in (low, high))
    valid &= (a >= 0) & (b >= 0)
    weight = (time - low).reshape(-1, *[1] * (values.ndim - 1))
    result = (1 - weight) * values[a] + weight * values[b]
    return np.where(valid.reshape(weight.shape), result, 0), valid


def synchronize(
    views: Views, rows: Rows, view_frame: NDArray[np.float64]
) -> tuple[
    tuple[PersonDetectionOutput, ...], tuple[PersonPoseFeaturesOutput, ...], list[Rows]
]:
    """Detections of the two players only, at the instants of cam0's frames."""
    detections, poses, owners = [], [], []
    for v, (detection, pose) in enumerate(
        zip(views.detections, views.poses, strict=True)
    ):
        boxes, points, seen = [], [], []
        for player in range(PLAYERS):
            own, time = rows[player, v], view_frame[v]
            box, valid = at_instants(own, detection.boxes_xyxy, time)
            point, _ = at_instants(own, pose.keypoints, time)
            # A joint is only as certain as the weaker of its two observations.
            score = pose.keypoints[..., 2]
            pair = [
                own[np.clip(f(time).astype(np.int64), 0, len(own) - 1)]
                for f in (np.floor, np.ceil)
            ]
            point[..., 2] = np.where(
                valid[:, None], np.minimum(score[pair[0]], score[pair[1]]), 0
            )
            boxes.append(box)
            points.append(point)
            seen.append(valid)
        mask = np.stack(seen, 1)  # frame, player
        frame, owner = np.nonzero(mask)
        offsets = np.r_[0, np.cumsum(mask.sum(1))].astype(np.int64)
        d, p = _table(
            pose,
            offsets,
            np.stack(boxes, 1)[frame, owner].astype(np.float32),
            np.ones(len(frame), np.float32),
            np.stack(points, 1)[frame, owner].astype(np.float32),
        )
        detections.append(d)
        poses.append(p)
        owners.append(owner.astype(np.int64))
    return tuple(detections), tuple(poses), owners


def locate(views: Views, view_frame: NDArray[np.float64]) -> Tracked:
    rows = identify(views, view_frame)
    detections, poses, owners = synchronize(views, rows, view_frame)
    people = tracked(views.source, views.cameras, detections, poses)
    for player, index in enumerate(player_order(people)):
        for v, owner in enumerate(owners):
            used = people.source_rows[index, v]
            if (owner[used[used >= 0]] != player).any():
                raise ValueError(f"{views.source.clip_id}: the two passes disagree")
    return Tracked(people, rows)


@dataclass(frozen=True)
class _Cameras:
    """The view selection reads no other field of the camera alignment."""

    cameras: tuple[PinholeCamera, ...]


def select_views(views: Views, rows: Rows) -> BodyViewSelectionOutput:
    """The standard choice of one camera per body, on that camera's own frames."""
    source = views.source
    shape = (len(source.camera_ids), source.num_frames, PLAYERS)
    uv: NDArray[np.float32] = np.zeros((*shape, 17, 2), np.float32)
    confidence: NDArray[np.float32] = np.zeros((*shape, 17), np.float32)
    boxes: NDArray[np.float32] = np.zeros((*shape, 3), np.float32)
    own = rows.transpose(1, 2, 0)
    for v, (detection, pose) in enumerate(
        zip(views.detections, views.poses, strict=True)
    ):
        frame, player = np.nonzero(own[v] >= 0)
        index = own[v, frame, player]
        uv[v, frame, player] = pose.keypoints[index, :, :2]
        confidence[v, frame, player] = pose.keypoints[index, :, 2].clip(0, 1)
        boxes[v, frame, player] = pose_boxes(detection.boxes_xyxy[index], CROPS)
    ids: Rows = np.arange(PLAYERS, dtype=np.int64)
    raw = ObjectObservations(
        source.camera_ids,
        source.size,
        source.fps,
        uv,
        confidence,
        own >= 0,
        np.broadcast_to(ids, (shape[0], PLAYERS)).copy(),
        boxes,
    )
    grouped = group_observations(raw, np.where(own >= 0, ids, -1), threshold=THRESHOLD)
    geometry = cast(CameraGeometryResult, _Cameras(views.cameras))
    result = BodyViewSelectionModule(source.camera_ids, max_frames=MAX_FRAMES).process(
        BodyViewSelectionInput(source, CameraAlignmentOutput(geometry), raw, grouped)
    )
    if [s.person_id for s in result.selections] != [0, 1] or any(
        not s.requests for s in result.selections
    ):
        raise ValueError(f"{source.clip_id}: no body crops for a player")
    return result


def save_tracked(
    path: Path, result: Tracked, selection: BodyViewSelectionOutput
) -> None:
    people = result.people
    order = player_order(people)
    skeleton, grouped = people.skeleton, people.grouped
    if people.raw.boxes_xys is None:
        raise ValueError("Tracked players require their boxes")
    arrays: dict[str, Any] = dict(
        rows=result.rows,
        joints=skeleton.positions[order],
        joint_valid=skeleton.valid[order],
        joint_reasons=skeleton.reasons[order],
        inliers=skeleton.inliers[order],
        reprojection_px=skeleton.reprojection_px[order],
        frame_ambiguous=people.frame_ambiguous[order],
        uv=people.raw.uv_px[:, :, order],
        confidence=people.raw.confidence[:, :, order],
        observed=people.raw.observed[:, :, order],
        boxes=people.raw.boxes_xys[:, :, order],
        body_camera=np.array(
            [CAMERAS.index(s.camera_id) for s in selection.selections], np.int8
        ),
    )
    if not np.array_equal(grouped.identities, np.sort(grouped.identities)):
        raise ValueError("Expected sorted identities")
    for person in selection.selections:
        for i, request in enumerate(person.requests):
            key = f"view/{person.person_id}/{i}/"
            arrays[key + "frames"] = request.source_frames
            arrays[key + "keypoints"] = request.keypoints
            arrays[key + "boxes"] = request.boxes_xys
            arrays[key + "observed"] = np.array(person.observed_samples[i], np.int64)
    np.savez(path, **arrays)


def load_tracked(directory: Path, name: str) -> dict[str, np.ndarray]:
    manifest = directory / "manifest.json"
    files = {
        r["clip"]: r["sha256"]
        for r in FileRef(manifest, file_sha256(manifest)).read_json()["clips"]
    }
    path = FileRef(directory / f"{name}.npz", files[name]).verify()
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def read_selection(
    directory: Path, name: str, videos: Videos
) -> BodyViewSelectionOutput:
    data = load_tracked(directory, name)
    source, cameras = videos.source(name), videos.cameras(name)
    selections = []
    for person in range(PLAYERS):
        camera = int(data["body_camera"][person])
        requests: list[BodyRecoveryRequest] = []
        counts = []
        while (key := f"view/{person}/{len(requests)}/") + "frames" in data:
            requests.append(
                BodyRecoveryRequest(
                    source.videos[camera].path,
                    data[key + "frames"],
                    data[key + "keypoints"],
                    data[key + "boxes"],
                    source.size,
                    cameras[camera].intrinsic,
                )
            )
            counts.append(int(data[key + "observed"]))
        selections.append(
            BodySelection(person, CAMERAS[camera], tuple(requests), tuple(counts))
        )
    return BodyViewSelectionOutput(tuple(selections))


def build(
    videos: Videos, stores: Path, balls: Path, names: Sequence[str], output: Path
) -> None:
    rows: list[dict[str, Any]] = []
    failed = []
    with publish(output) as pending:
        for name in names:
            views, digest = read_views(
                stores / name, videos.source(name), videos.cameras(name)
            )
            with np.load(balls / f"{name}.npz", allow_pickle=False) as ball:
                view_frame = ball["view_frame"][0]
            try:
                result = locate(views, view_frame)
                selection = select_views(views, result.rows)
            except ValueError as error:
                # One run names every clip that needs a look. None is left out.
                failed.append(f"{name}: {error}")
                print("FAILED", failed[-1], flush=True)
                continue
            path = pending / f"{name}.npz"
            save_tracked(path, result, selection)
            valid = result.people.skeleton.valid[player_order(result.people)]
            rows.append(
                dict(
                    clip=name,
                    sha256=file_sha256(path),
                    observations_sha256=digest,
                    frames=views.source.num_frames,
                    located=[int(v.any(-1).sum()) for v in valid],
                )
            )
            print(name, rows[-1]["frames"], rows[-1]["located"], flush=True)
        if failed:
            raise ValueError("Players not located in " + "; ".join(failed))
        save_json(
            dict(
                videos_sha256=videos.sha256,
                balls_sha256=file_sha256(balls / "manifest.json"),
                code_sha256=file_sha256(Path(__file__)),
                clips=rows,
            ),
            pending / "manifest.json",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("videos", "stores", "balls", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--videos-sha256", required=True)
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    videos = Videos(args.videos, args.videos_sha256)
    names = videos.names(trial=args.trial)
    build(videos, args.stores, args.balls, names, args.output)


if __name__ == "__main__":
    main()

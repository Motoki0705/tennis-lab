"""The improved 3D of match_001 as single views, in the slots of the reviewed teacher.

The 3D (``multiview.placement`` and ``multiview.match_ball``) is on cam0's clock. Every
view takes it at its own instants, through the clocks and the repeated pictures of
``multiview.match_cameras``. The players keep the slots that the reviewed teacher gave
them, from one decision per clip. Each view also gets the camera of the new calibration.

When the ball is in play is read from a file, because people still work on it. The file
names the 3D it belongs to and says whether both are confirmed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from src.tasks.base.annotation.contracts import Digest, Document
from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
)
from src.utils.geometry.triangulation import PinholeCamera

from ..features.inputs import Row
from ..multiview.inspect_match import played
from ..multiview.match_ball import VERSION as BALL_VERSION
from ..multiview.match_cameras import MatchCameras, Motion
from ..multiview.placement import VERSION as PLACED_VERSION
from ..multiview.teacher import ball_arrays, player_arrays
from .contacts import Text
from .inputs import CAMERAS, SCALE, SOURCE_SIZE, Arrays, calibration

MATCH = "match_001"
# Mean distance of the pelves over a clip. Old and new 3D of one player lie within
# 0.13 m in the 55 clips, and an exchange of two players adds 3.7 m or more to each.
SAME_M = 0.5
MARGIN_M = 1.0
Frame = Annotated[int, Field(ge=0)]


class Sources(Document):
    """SHA-256 of three manifests and of the file with the cameras."""

    placed: Digest
    balls: Digest
    players: Digest
    cameras: Digest


class Play(Document):
    """Release to last contact of every point, in frames of cam0, both included."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    version: Text
    match: Literal["match_001"]
    status: Literal["provisional", "confirmed"]
    sources: Sources
    intervals: dict[str, tuple[tuple[Frame, Frame], ...]]
    excluded: dict[str, Text]

    def spans(self, clip: str) -> list[Row]:
        rows: list[Row] = played(clip, self.intervals[clip])
        return rows


def read_play(path: Path, clips: set[str]) -> tuple[Play, str]:
    raw = path.read_bytes()
    json_object(raw, path.name)  # Reject duplicate keys before typed validation.
    play = Play.model_validate_json(raw)
    if (
        play.intervals.keys() | play.excluded.keys() != clips
        or play.intervals.keys() & play.excluded.keys()
    ):
        raise ValueError("Every clip needs either its intervals or a reason")
    for clip, spans in play.intervals.items():
        ends = [frame for span in spans for frame in span]
        if not spans or ends != sorted(ends):
            raise ValueError(f"{clip}: expected ascending intervals")
    return play, str(file_sha256(path))


@dataclass(frozen=True)
class Directories:
    placed: Path
    balls: Path
    players: Path
    cameras: Path


class Improved:
    """Files of one version of the 3D that were made from each other."""

    def __init__(self, paths: Directories) -> None:
        manifests = {
            name: getattr(paths, name) / "manifest.json"
            for name in ("placed", "balls", "players")
        }
        found = {name: str(file_sha256(path)) for name, path in manifests.items()}
        self.sources = Sources(**found, cameras=str(file_sha256(paths.cameras)))
        placed, balls, players = (
            FileRef(manifests[name], found[name]).read_json() for name in manifests
        )
        cameras = self.sources.cameras
        if (
            (placed["version"], balls["version"]) != (PLACED_VERSION, BALL_VERSION)
            or (balls["match"], players["match"]) != (MATCH, MATCH)
            or placed["balls_sha256"] != found["balls"]
            or placed["players_sha256"] != found["players"]
            or (balls["cameras_sha256"], players["cameras_sha256"])
            != (cameras, cameras)
        ):
            raise ValueError(
                "The 3D, its players, ball and cameras are not one version"
            )
        self.paths = paths
        self.cameras = MatchCameras(paths.cameras, MATCH)
        if (
            tuple(c.camera_id for c in self.cameras.cameras) != CAMERAS
            or self.cameras.size != SOURCE_SIZE
            or self.cameras.lenses
        ):
            raise ValueError("Expected the four cameras of match_001 without a lens")
        self.files = {
            name: {row["clip"]: row["sha256"] for row in doc["clips"]}
            for name, doc in (("placed", placed), ("balls", balls))
        }

    def read(self, clip: str) -> tuple[Arrays, Arrays]:
        """The bodies on cam0's clock, and the ball at the frames of every view."""
        name = f"{MATCH}-{clip}"
        result = []
        for part in ("placed", "balls"):
            path = getattr(self.paths, part) / f"{name}.npz"
            with np.load(
                FileRef(path, self.files[part][name]).verify(), allow_pickle=False
            ) as data:
                result.append(dict(data))
        return result[0], result[1]

    def camera(self, clip: str, view: int, frames: int) -> tuple[Arrays, Row]:
        return view_camera(self.cameras.motion(clip, frames), view, frames)


def view_camera(motion: Motion, view: int, frames: int) -> tuple[Arrays, Row]:
    """One camera for the whole clip, in the model's picture, facing +Y.

    The middle over time of what the motion does at the principal point moves that
    point. The report has what stays, over the whole picture, in the model's pixels.
    """
    camera = motion.cameras[view]
    own = np.arange(frames)
    views = np.full(frames, view)
    centre = camera.intrinsic[:2, 2]
    shift = np.median(motion.off(views, own, np.tile(centre, (frames, 1))), axis=0)
    intrinsic = camera.intrinsic.copy()
    intrinsic[:2, 2] += shift
    columns, rows = (np.linspace(0, size - 1, 9) for size in SOURCE_SIZE)
    grid = np.stack(np.meshgrid(columns, rows), -1).reshape(-1, 2)
    left = motion.off(views, own, np.tile(grid, (frames, 1, 1))) - shift
    size = np.linalg.norm(left * SCALE, axis=-1)
    moved = PinholeCamera(
        camera.camera_id, intrinsic, camera.rotation, camera.translation
    )
    return calibration(moved), dict(
        shift_px=(shift * SCALE).round(4).tolist(),
        left_px={
            name: float(np.percentile(size, q))
            for name, q in (("median", 50), ("p90", 90), ("max", 100))
        },
    )


def same_players(
    new: NDArray[np.floating],
    new_valid: NDArray[np.bool_],
    old: NDArray[np.floating],
    old_valid: NDArray[np.bool_],
) -> tuple[list[int], Row]:
    """The new player [player,F,3] in each old slot [F,4,3], for the whole clip.

    Both are pelves of the same instants in one frame of the court.
    """
    distance = np.empty((4, 4))
    for slot, player in np.ndindex(4, 4):
        both = new_valid[player] & old_valid[:, slot]
        if not both.any():
            raise ValueError(f"No common time of slot {slot} and player {player}")
        apart = new[player, both] - old[both, slot]
        distance[slot, player] = np.linalg.norm(apart, axis=-1).mean()
    costs = {
        order: float(sum(distance[slot, p] for slot, p in enumerate(order)))
        for order in permutations(range(4))
    }
    best, second = sorted(costs, key=lambda order: costs[order])[:2]
    # The next best order exchanges two players.
    margin = (costs[second] - costs[best]) / 2
    chosen = [float(distance[slot, p]) for slot, p in enumerate(best)]

    def side(y: NDArray[np.floating]) -> float:
        return float(np.sign(np.median(y)))

    if any(
        side(new[p, new_valid[p], 1]) != side(old[old_valid[:, slot], slot, 1])
        for slot, p in enumerate(best)
    ):
        raise ValueError(f"A player would change the team: {best}")
    if margin < MARGIN_M or max(chosen) > SAME_M:
        raise ValueError(
            f"Uncertain players: {np.round(chosen, 2)} m apart, margin {margin:.2f} m"
        )
    return list(best), dict(
        players=list(best),
        distance_m=np.round(chosen, 4).tolist(),
        margin_m=round(margin, 4),
    )


def tracks_of_slots(
    placed: Arrays, reviewed: Mapping[str, Arrays]
) -> tuple[dict[int, int], Row]:
    """The new player of every old track. ``reviewed`` holds the teachers of a clip."""
    first = reviewed[CAMERAS[0]]
    frame = first["frame"]
    order, record = same_players(
        placed["position"][:, frame],
        (placed["position_valid"] & ~placed["off_hips"])[:, frame],
        first["player_position"],
        first["player_smpl_valid"],
    )
    tracks = first["player_track_ids"].tolist()
    if any(
        set(t["player_track_ids"].tolist()) != set(tracks) for t in reviewed.values()
    ):
        raise ValueError("The views of the reviewed teacher hold other players")
    return dict(zip(tracks, order, strict=True)), record


def view_teacher(
    table: Arrays,
    placed: Arrays,
    ball: Arrays,
    points: Sequence[Row],
    camera: int,
    order: Sequence[int],
) -> Arrays:
    """``order`` holds the player of ``placed`` in each slot of this view."""
    frame, turn = table["frame"], bool(table["half_turn"])
    # At frame F of this view, the position on cam0's frame axis.
    time = ball["view_frame"][camera, 0, frame]
    sampled = dict(
        xyz=ball["ball_3d"][camera, frame], valid=ball["valid"][camera, frame]
    )
    sides = []
    for first in (0, 2):
        # ``player_arrays`` takes the pair at -Y and +Y, and returns the near one first.
        pair = list(order[first : first + 2])
        chosen = {
            name: value[pair[::-1] if turn else pair] for name, value in placed.items()
        }
        sides.append(player_arrays(chosen, time, camera, turn))
    static = {"smpl_betas", "scale", "body_camera", "body_camera_matches"}
    players = {
        name: np.concatenate(
            [side[name] for side in sides], axis=0 if name in static else 1
        )
        for name in sides[0]
        if name != "player_track_ids"
    }
    return dict(
        frame=frame,
        cam0_frame=time,
        player_track_ids=np.array(order, np.int64),
        **ball_arrays(sampled, points, time, turn),
        **players,
    )

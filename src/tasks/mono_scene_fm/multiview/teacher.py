"""3D teachers of every view, from the shared reconstruction on cam0's clock.

Each view takes the bodies and the ball at its own instants. A value between two
frames of cam0 needs both of them. The remaining input values are filled, as in the
match_001 teacher, but their weight is zero. The status is that of the points in play:
a proposal, or confirmed by a person.

``player_pelvis_weight`` marks the times with a position. Some of them have no body
(``player_weight`` is zero there), because left and right were undecided. That position
is the smoothed middle of the hips (``placement.root_positions``), which
``player_position_smoothed`` says. Only the losses of the pelvis may read it.

A time ``off_hips`` (``placement.OFF_HIPS_M``) has no weight at all, nor joints.

The files hold two players: near the camera, then far. ``MeijiTeacher`` puts them in
the slots that the single-view skeleton occupies.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.geometry.rotation_conversions import matrix_to_rotation_6d
from src.utils.io import save_json

from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import Arrays, court_rotation
from ..generate_dataset.players import body_rotations, fill_motion
from ..models.transformer import PlayerSlots
from ..training.data import check_teacher
from .inputs import MeijiInputs
from .placement import VERSION as PLACED_VERSION
from .players import PLAYERS
from .source import CAMERAS

VERSION = "meiji3-teacher-v4"
# An empty slot holds an identity body of weight zero, from a camera that no rig of
# this version has.
IDENTITY_6D = np.array([1, 0, 0, 0, 1, 0], np.float32)
EMPTY = dict(
    root_6d=IDENTITY_6D,
    body_6d=IDENTITY_6D,
    scale=1,
    body_camera=len(CAMERAS),
    player_track_ids=-1,
)


def bracket(
    time: NDArray[np.float64], valid: NDArray[np.bool_]
) -> tuple[
    NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_]
]:
    """The two frames around every instant. Both must exist and be valid."""
    low, high = (f(time).astype(np.int64) for f in (np.floor, np.ceil))
    inside = (low >= 0) & (high < len(valid))
    low, high = (np.clip(i, 0, len(valid) - 1) for i in (low, high))
    weight = np.where(inside, time - low, 0)
    return low, high, weight, inside & valid[low] & valid[high]


def between(
    values: NDArray[np.floating], time: NDArray[np.float64], valid: NDArray[np.bool_]
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Linear in the first axis. Rows without support are zero."""
    low, high, weight, ok = bracket(time, valid)
    w = weight.reshape(-1, *[1] * (values.ndim - 1))
    # Rows without support may hold NaN.
    a, b = (np.where(ok.reshape(w.shape), values[i], 0) for i in (low, high))
    return ((1 - w) * a + w * b).astype(np.float32), ok


def rotations_between(
    values: NDArray[np.float32], time: NDArray[np.float64], valid: NDArray[np.bool_]
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """[T,J,3,3] along the shortest rotation. Rows without support are zero."""
    low, high, weight, ok = bracket(time, valid)
    result: NDArray[np.float32] = np.zeros((len(time), *values.shape[1:]), np.float32)
    if ok.any():
        a = Rotation.from_matrix(values[low[ok]].reshape(-1, 3, 3))
        b = Rotation.from_matrix(values[high[ok]].reshape(-1, 3, 3))
        w: NDArray[np.float64] = np.repeat(weight[ok], values.shape[1])[:, None]
        turn = a * Rotation.from_rotvec(w * (a.inv() * b).as_rotvec())
        result[ok] = turn.as_matrix().reshape(-1, *values.shape[1:])
    return result, ok


def play_intervals(points: Sequence[Row]) -> NDArray[np.int32]:
    """Release to end of every point, faults included, in cam0 frames."""
    rows = [
        (p["release"]["frame"], p["end_frame"])
        for p in points
        if p["release"] and p["release"]["frame"] is not None
    ]
    result: NDArray[np.int32] = np.array(rows, np.int32).reshape(-1, 2)
    if (result[:, 0] > result[:, 1]).any():
        raise ValueError("A point ends before its release")
    return result


def ball_arrays(
    ball: Arrays, points: Sequence[Row], time: NDArray[np.float64], half_turn: bool
) -> Arrays:
    """``ball`` is already sampled at this view's own frames."""
    intervals = play_intervals(points)
    inside = (time[:, None] >= intervals[:, 0]) & (time[:, None] <= intervals[:, 1])
    in_play: NDArray[np.bool_] = inside.any(axis=1)
    weight = in_play & ball["valid"]
    xyz = np.where(ball["valid"][:, None], ball["xyz"], 0) @ court_rotation(half_turn).T
    return dict(
        ball_3d=xyz.astype(np.float32),
        ball_weight=weight.astype(np.float32),
        ball_intervals=intervals,
        ball_in_play=in_play,
    )


def player_arrays(
    placed: Arrays, time: NDArray[np.float64], camera: int, half_turn: bool
) -> Arrays:
    """Two players, near then far. ``placed`` is [-Y, +Y] on cam0's clock."""
    turn = court_rotation(half_turn)
    order = [1, 0] if half_turn else [0, 1]
    columns: dict[str, list[np.ndarray]] = {}
    for p in order:
        kept = ~placed["off_hips"][p]
        valid = placed["valid"][p] & kept
        matrices = body_rotations(
            placed["yaw"][p],
            placed["global_orient"][p],
            placed["body_pose"][p],
            valid,
            turn,
        )
        position, located = between(
            placed["position"][p] @ turn.T, time, placed["position_valid"][p] & kept
        )
        rotations, seen = rotations_between(matrices, time, valid)
        if (seen & ~located).any():
            raise ValueError("A body without a position")
        if seen.any():
            _, rotations = fill_motion(position, rotations, seen)
        else:  # Weight zero for the whole view. The manifest names the player.
            rotations[:] = np.eye(3)
        if located.any():
            position, _ = fill_motion(position, rotations, located)
        six = matrix_to_rotation_6d(torch.from_numpy(rotations)).numpy()
        joints = [
            between(
                placed["joints"][p, :, j] @ turn.T,
                time,
                placed["joint_valid"][p, :, j] & kept,
            )
            for j in range(17)
        ]
        for name, value in dict(
            player_position=position,
            root_6d=six[:, 0],
            body_6d=six[:, 1:],
            player_smpl_valid=seen,
            player_pelvis_weight=located.astype(np.float32),
            player_position_smoothed=located & ~seen,
            player_kp_3d=np.stack([j[0] for j in joints], 1),
            player_kp_3d_vis=np.stack([j[1] for j in joints], 1),
        ).items():
            columns.setdefault(name, []).append(value)
    result = {name: np.stack(values, 1) for name, values in columns.items()}
    body_camera = placed["body_camera"][order]
    return dict(
        **result,
        player_weight=result["player_smpl_valid"].astype(np.float32),
        smpl_betas=placed["betas"][order],
        scale=placed["scale"][order],
        body_camera=body_camera,
        body_camera_matches=body_camera == camera,
        player_track_ids=np.array(order, np.int64),
    )


def in_slots(teacher: Arrays, slots: PlayerSlots) -> Arrays:
    """Two players into the two occupied slots of four."""
    occupied = np.flatnonzero(slots)
    if len(occupied) != PLAYERS or occupied[0] >= 2 or occupied[1] < 2:
        raise ValueError("Expected one occupied slot per side")
    result = dict(teacher)
    # Per player, not per frame.
    static = {
        "smpl_betas",
        "scale",
        "body_camera",
        "body_camera_matches",
        "player_track_ids",
    }
    for name in teacher:
        if name in static:
            value = teacher[name]
            full = np.empty((4, *value.shape[1:]), value.dtype)
            full[:] = EMPTY.get(name, 0)
            full[occupied] = value
        elif name.startswith(("player_", "root_", "body_")):
            value = teacher[name]
            full = np.empty((len(value), 4, *value.shape[2:]), value.dtype)
            full[:] = EMPTY.get(name, 0)
            full[:, occupied] = value
        else:
            continue
        result[name] = full
    return result


def targets(
    row: Row,
    table: Arrays,
    placed: Arrays,
    ball: Mapping[str, NDArray[np.floating]],
    points: Sequence[Row],
) -> Arrays:
    camera = CAMERAS.index(row["camera"])
    frame, turn = table["frame"], bool(table["half_turn"])
    # At frame F of this view, the position on cam0's frame axis.
    time = ball["view_frame"][camera, 0, frame]
    sampled = dict(
        xyz=ball["ball_3d"][camera, frame], valid=ball["valid"][camera, frame]
    )
    return dict(
        frame=frame,
        cam0_frame=time,
        **ball_arrays(sampled, points, time, turn),
        **player_arrays(placed, time, camera, turn),
    )


def verified(directory: Path) -> tuple[dict[str, FileRef], str]:
    manifest = directory / "manifest.json"
    digest = file_sha256(manifest)
    doc = FileRef(manifest, digest).read_json()
    return {
        r["clip"].replace("/", "-"): FileRef(
            directory / f"{r['clip'].replace('/', '-')}.npz", r["sha256"]
        )
        for r in doc["clips"]
    }, digest


def build(
    source: MeijiInputs,
    rows: Sequence[Row],
    bodies: Path,
    balls: Path,
    events: Path,
    output: Path,
) -> str:
    placed, bodies_sha = verified(bodies)
    version = FileRef(bodies / "manifest.json", bodies_sha).read_json().get("version")
    if version != PLACED_VERSION:
        raise ValueError(f"{bodies}: expected {PLACED_VERSION}")
    tracks, balls_sha = verified(balls)
    in_play: Row = json.loads((events / "manifest.json").read_bytes())
    points = FileRef(events / "points.json", in_play["files"]["points.json"])
    by_clip: dict[str, list[Row]] = {}
    for point in json.loads(points.verify().read_bytes()):
        by_clip.setdefault(point["clip"].replace("/", "-"), []).append(point)
    examples, without_body = [], []
    with publish(output) as pending:
        for row in rows:
            clip, table = row["clip"], source.read(row)
            with np.load(placed[clip].verify(), allow_pickle=False) as z:
                body = dict(z)
            with np.load(tracks[clip].verify(), allow_pickle=False) as z:
                ball = {k: z[k] for k in ("ball_3d", "valid", "view_frame")}
            arrays = targets(row, table, body, ball, by_clip.get(clip, []))
            path = pending / row["file"]
            np.savez(path, **arrays)
            for i, side in enumerate(("near", "far")):
                if not arrays["player_smpl_valid"][:, i].any():
                    without_body.append(f"{path.stem}/{side}")
            examples.append(
                dict(
                    **{
                        k: row[k] for k in ("clip", "camera", "split", "file", "frames")
                    },
                    sha256=file_sha256(path),
                    input_sha256=row["sha256"],
                    valid_players=int(arrays["player_smpl_valid"].sum()),
                    located_players=int(arrays["player_pelvis_weight"].sum()),
                    ball_frames=int(arrays["ball_weight"].sum()),
                    in_play_frames=int(arrays["ball_in_play"].sum()),
                )
            )
        save_json(
            dict(
                schema_version=1,
                version=VERSION,
                status=in_play["status"],
                inputs_sha256=source.manifest_sha,
                bodies_sha256=bodies_sha,
                balls_sha256=balls_sha,
                points_sha256=in_play["files"]["points.json"],
                code_sha256=file_sha256(Path(__file__)),
                without_body=without_body,
                examples=examples,
            ),
            pending / "manifest.json",
        )
        result = str(file_sha256(pending / "manifest.json"))
    print(f"without body: {len(without_body)} of {2 * len(rows)}", *without_body)
    return result


class MeijiTeacher:
    def __init__(self, source: MeijiInputs, directory: Path, digest: str):
        self.directory, self.sha256 = directory, digest
        doc = FileRef(directory / "manifest.json", digest).read_json()
        if (
            doc["schema_version"] != 1
            or doc["version"] != VERSION
            or doc["inputs_sha256"] != source.manifest_sha
        ):
            raise ValueError("Incompatible Meiji teacher")
        self.status: str = doc["status"]
        self.records = {r["file"]: r for r in doc["examples"]}

    def read(self, row: Row, table: Arrays, slots: PlayerSlots) -> Arrays:
        record = self.records[row["file"]]
        if record["input_sha256"] != row["sha256"]:
            raise ValueError(f"{row['file']}: teacher of another input table")
        path = FileRef(self.directory / row["file"], record["sha256"]).verify()
        with np.load(path, allow_pickle=False) as z:
            teacher = in_slots(dict(z), slots)
        check_teacher(teacher, table, row, record)
        if record["located_players"] != teacher["player_pelvis_weight"].sum():
            raise ValueError(f"{row['file']}: other times with a position")
        return teacher


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "bodies", "balls", "events", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    source = MeijiInputs(args.inputs)
    rows = source.trial() if args.trial else source.rows
    print(build(source, rows, args.bodies, args.balls, args.events, args.output))


if __name__ == "__main__":
    main()

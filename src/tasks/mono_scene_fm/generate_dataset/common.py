"""Two teachers of match_001 for one comparison: only their values and cameras differ.

The reviewed and the improved teacher support different times. Here the ball, the pelvis,
the pose and the static body are kept where both support them, each on its own. Both
bundles hold the same weights and statistics. Every other value is filled by one rule from
the common times of its own teacher, because all tokens see each other also without a loss.

``play`` writes a provisional file of the points from the reviewed teacher, ``build`` both
bundles. ``training.data.CommonTeacher`` reads them.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.geometry.rotation_conversions import (
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)
from src.utils.io import save_json

from ..ball.audit import TEACHER
from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..multiview.teacher import EMPTY
from ..training.data import (
    CAMERA,
    COMMON_NEW,
    COMMON_OLD,
    FIXED_2D,
    Example,
    camera_sha256,
    check_teacher,
    read_teacher,
    save_statistics,
    statistics,
)
from .dataset import example_name, provenance, publish
from .improved import (
    MATCH,
    Directories,
    Improved,
    read_play,
    tracks_of_slots,
    view_teacher,
)
from .inputs import CAMERAS, Arrays
from .players import fill_motion

SUPPORT = {
    "ball": "ball_weight",
    "pelvis": "player_pelvis_weight",
    "pose": "player_weight",
}
Masks = dict[str, NDArray[np.bool_]]
# What the evaluation reads about the contacts, from the annotations of the match.
EVENTS = ("event_frame", "event_kind", "event_in_point")
NOTE_2D = (
    "2Dは旧校正の割り当てのまま固定。骨格の選手の枠は旧校正の K/R/t で決めたもので、"
    "新校正では割り当て直していない。骨格・球の2D・映像の特徴は全条件で同じで、"
    "条件の間で替わるのは束の K/R/t と3Dの教師だけ。"
)


def common_masks(old: Arrays, new: Arrays) -> Masks:
    """The ball [F], pelvis [F,4], pose [F,4] and joints [F,4,17] that both support."""
    masks = {name: (old[key] > 0) & (new[key] > 0) for name, key in SUPPORT.items()}
    if (masks["pose"] & ~masks["pelvis"]).any():
        raise ValueError("A common pose without a common pelvis")
    masks["joints"] = old["player_kp_3d_vis"] & new["player_kp_3d_vis"]
    return masks


def filled_ball(
    values: NDArray[np.float32], known: NDArray[np.bool_]
) -> NDArray[np.float32]:
    """Linear between the known times, and constant beyond them. Zero without any."""
    if not known.any():
        return np.zeros_like(values)
    time = np.arange(len(values))
    columns = [np.interp(time, time[known], column[known]) for column in values.T]
    result: NDArray[np.float32] = np.stack(columns, -1).astype(np.float32)
    result[known] = values[known]
    return result


def filled_player(
    position: NDArray[np.float32],
    six: NDArray[np.float32],
    located: NDArray[np.bool_],
    seen: NDArray[np.bool_],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """[F,3] and [F,22,6] of one player, from the known positions and poses alone."""
    frames = len(position)
    still = np.tile(np.eye(3, dtype=np.float32), (frames, 22, 1, 1))
    points: NDArray[np.float32] = np.zeros_like(position)
    points[located] = position[located]
    if located.any():
        points, _ = fill_motion(points, still, located)
    turns = still
    if seen.any():
        known = torch.from_numpy(six[seen])
        turns[seen] = rotation_6d_to_matrix(known).numpy()
        _, turns = fill_motion(points, turns, seen)
    result: NDArray[np.float32] = matrix_to_rotation_6d(torch.from_numpy(turns)).numpy()
    result[seen] = six[seen]
    return points, result


def restricted(teacher: Arrays, masks: Masks) -> Arrays:
    """One teacher with the common weights, and its other values filled from them."""
    ball, pelvis, pose = (masks[name] for name in SUPPORT)
    active = pose.any(0)
    six = np.concatenate((teacher["root_6d"][:, :, None], teacher["body_6d"]), 2)
    players = [
        filled_player(
            teacher["player_position"][:, p], six[:, p], pelvis[:, p], pose[:, p]
        )
        for p in range(4)
    ]
    six = np.stack([turns for _, turns in players], 1)
    joints = np.where(masks["joints"][..., None], teacher["player_kp_3d"], 0)
    return dict(
        ball_3d=filled_ball(teacher["ball_3d"], ball),
        ball_weight=ball.astype(np.float32),
        player_position=np.stack([points for points, _ in players], 1),
        root_6d=six[:, :, 0],
        body_6d=six[:, :, 1:],
        smpl_betas=np.where(active[:, None], teacher["smpl_betas"], np.float32(0)),
        scale=np.where(active, teacher["scale"], np.float32(EMPTY["scale"])),
        player_smpl_valid=pose,
        player_weight=pose.astype(np.float32),
        player_pelvis_weight=pelvis.astype(np.float32),
        player_position_smoothed=pelvis & ~pose,
        player_kp_3d=joints.astype(np.float32),
        player_kp_3d_vis=masks["joints"],
        body_camera=teacher["body_camera"],
        body_camera_matches=teacher["body_camera_matches"],
    )


def pair_teachers(
    old: Arrays, new: Arrays, table: Arrays, camera: Arrays
) -> tuple[Arrays, Arrays, Masks]:
    """The bundles' files of one view. ``camera`` belongs to the improved teacher."""
    for t in (old, new):
        if not np.array_equal(t["frame"], table["frame"]):
            raise ValueError("The teachers are at other times than the input")
    if bool(camera["half_turn"]) != bool(table["half_turn"]):
        raise ValueError("The new camera stands on the other side")
    masks = common_masks(old, new)
    shared = dict(
        frame=table["frame"],
        cam0_frame=new["cam0_frame"],
        ball_intervals=new["ball_intervals"],
        **{key: old[key] for key in EVENTS},
    )
    return (
        dict(shared, **restricted(old, masks), **{k: table[k] for k in CAMERA}),
        dict(shared, **restricted(new, masks), **{k: camera[k] for k in CAMERA}),
        masks,
    )


def support(old: Arrays, new: Arrays, masks: Masks) -> Row:
    """Numbers of times, and for the players one number per slot."""
    result: Row = {}
    for name, key in SUPPORT.items():
        a, b, both = old[key] > 0, new[key] > 0, masks[name]
        result[name] = {
            label: mask.sum(0).tolist()
            for label, mask in dict(
                old=a, new=b, common=both, old_only=a & ~both, new_only=b & ~both
            ).items()
        }
    return result


def without_support(masks: Masks) -> list[str]:
    """Objects whose values are fixed, the same in both bundles."""
    names = [] if masks["ball"].any() else ["ball"]
    for name in ("pelvis", "pose"):
        empty = np.flatnonzero(~masks[name].any(0))
        names.extend(f"{name}/{slot + 1}" for slot in empty)
    return names


def totals(examples: list[Row]) -> Row:
    """Sums over the views of a split, players per slot."""
    result: Row = {}
    for split in ("train", "val"):
        rows = [r for r in examples if r["split"] == split]
        result[split] = dict(
            clips=len({r["clip"] for r in rows}),
            examples=len(rows),
            frames=sum(r["frames"] for r in rows),
            **{
                name: {
                    label: np.sum(
                        [r["support"][name][label] for r in rows], axis=0
                    ).tolist()
                    for label in ("old", "new", "common", "old_only", "new_only")
                }
                for name in SUPPORT
                if rows
            },
        )
    return result


def reviewed_rows(directory: Path) -> tuple[Row, dict[str, Row]]:
    doc = FileRef(directory / "manifest.json", TEACHER).read_json()
    return doc, {r["file"]: r for r in doc["examples"]}


def build(
    source: VideoInputs,
    reviewed: Path,
    improved: Improved,
    play_path: Path,
    output: Path,
) -> Row:
    labels, records = reviewed_rows(reviewed)
    clips = sorted({r["clip"] for r in source.rows})
    play, play_sha = read_play(play_path, set(clips))
    if play.sources != improved.sources:
        raise ValueError("The points in play belong to another version of the 3D")
    versions = (COMMON_OLD, COMMON_NEW)
    examples: dict[str, list[Row]] = {v: [] for v in versions}
    train: list[Example] = []
    players, cameras = {}, {}
    fixed: list[str] = []
    digest = sha256()
    with (
        publish(output / COMMON_OLD / "teacher") as old_files,
        publish(output / COMMON_NEW / "teacher") as new_files,
    ):
        directories = dict(zip(versions, (old_files, new_files), strict=True))
        for clip in clips:
            if clip in play.excluded:
                continue
            rows = {r["camera"]: r for r in source.rows if r["clip"] == clip}
            tables = {name: source.read(row) for name, row in rows.items()}
            old = {
                name: read_teacher(reviewed, records[row["file"]], row, tables[name])
                for name, row in rows.items()
            }
            placed, ball = improved.read(clip)
            slots, players[clip] = tracks_of_slots(placed, old)
            for view, name in enumerate(CAMERAS):
                row, table = rows[name], tables[name]
                order = [slots[t] for t in old[name]["player_track_ids"].tolist()]
                new = view_teacher(table, placed, ball, play.spans(clip), view, order)
                camera, moved = improved.camera(clip, view, int(table["num_frames"]))
                cameras[f"{clip}-{name}"] = moved
                *pair, masks = pair_teachers(old[name], new, table, camera)
                empty = without_support(masks)
                fixed.extend(f"{clip}-{name}/{which}" for which in empty)
                for key in ("ball", "pelvis", "pose", "joints"):
                    digest.update(np.packbits(masks[key]).tobytes())
                for version, arrays in zip(versions, pair, strict=True):
                    file = directories[version] / example_name(clip, name)
                    np.savez(file, **arrays)
                    record = dict(
                        clip=clip,
                        camera=name,
                        split=row["split"],
                        file=file.name,
                        frames=row["frames"],
                        sha256=file_sha256(file),
                        input_sha256=row["sha256"],
                        camera_sha256=camera_sha256(arrays),
                        valid_players=int(masks["pose"].sum()),
                        located_players=int(masks["pelvis"].sum()),
                        ball_frames=int(masks["ball"].sum()),
                        support=support(old[name], new, masks),
                    )
                    check_teacher(arrays, table, row, record)
                    examples[version].append(record)
                if row["split"] == "train":
                    train.append(Example(row, table, pair[0], ()))
        # Once, from the reviewed values at the common times of train.
        stats = statistics(train)
        summary = totals(examples[COMMON_OLD])
        shared = dict(
            status=play.status,
            inputs_sha256=INPUT_SHA,
            fixed_2d=dict(manifests=FIXED_2D, note=NOTE_2D),
            masks_sha256=digest.hexdigest(),
            sources=dict(
                reviewed=dict(version=labels["version"], sha256=TEACHER),
                improved=play.sources.model_dump(),
                play=dict(version=play.version, sha256=play_sha),
            ),
            intervals={c: [list(s) for s in v] for c, v in play.intervals.items()},
            excluded=play.excluded,
            players=players,
            cameras=cameras,
            fixed_values=fixed,
            counts=summary,
        )
        for version, directory in directories.items():
            file = save_statistics(stats, directory / "statistics.npz")
            save_json(
                dict(
                    provenance(version),
                    **shared,
                    statistics_sha256=file_sha256(file),
                    examples=examples[version],
                ),
                directory / "manifest.json",
            )
    return summary


def provisional_play(reviewed: Path, sources: Mapping[str, str]) -> Row:
    """The intervals of the reviewed teacher, until the new ones are confirmed."""
    _, records = reviewed_rows(reviewed)
    intervals: dict[str, list[list[int]]] = {}
    for row in records.values():
        path = FileRef(reviewed / row["file"], row["sha256"]).verify()
        with np.load(path, allow_pickle=False) as data:
            spans = data["ball_intervals"].tolist()
        if intervals.setdefault(row["clip"], spans) != spans:
            raise ValueError(f"{row['clip']}: the views have other intervals")
    return dict(
        schema_version=1,
        version="match001-play-reviewed-v1",
        match=MATCH,
        status="provisional",
        sources=dict(sources),
        intervals=intervals,
        excluded={},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("play", "build"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--placed", type=Path, required=True)
    parser.add_argument("--balls", type=Path, required=True)
    parser.add_argument("--players", type=Path, required=True)
    parser.add_argument("--cameras", type=Path, required=True)
    parser.add_argument("--play", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, help="build: gets VERSION/teacher, as in mono_scene_fm"
    )
    args = parser.parse_args()
    if (args.stage == "build") != (args.output is not None):
        parser.error("--output belongs to build")
    torch.set_num_threads(1)
    source = VideoInputs(args.data)
    reviewed = source.inputs.parent / "teacher"
    improved = Improved(
        Directories(args.placed, args.balls, args.players, args.cameras)
    )
    if args.stage == "play":
        if args.play.exists():
            raise FileExistsError(args.play)
        doc = provisional_play(reviewed, improved.sources.model_dump())
        print(save_json(doc, args.play))
        return
    print(build(source, reviewed, improved, args.play, args.output))


if __name__ == "__main__":
    main()

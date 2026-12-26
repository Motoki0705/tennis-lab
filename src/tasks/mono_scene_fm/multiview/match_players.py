"""CPU stages: the players stage on a match of the standard pipeline.

A match has no choice of each camera alone. The match of the views takes its place: what
it finds among the detections, then what it finds after a mixed left and right was
repaired. ``boxes`` draws a box from the 3D of the other views where both find nobody,
``match_poses drawn`` reads it, and ``players`` keeps the skeleton while the views agree.
The rules are those of the Meiji-3 teacher. One is added: ``rejoin`` continues a player with
a track that the selection left out. ``left_out`` of the manifest lists those tracks, taken
back or not, as the last match of the views found them. ``players`` matches the views again
after it repaired names and added boxes. ``vanished`` counts the times at which the first
match had a player and the last one has nobody, and ``vanished_frames`` says where.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json
from src.utils.paths import PROJECT_ROOT

from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from . import (
    fill_boxes,
    filling,
    handedness,
    match_cameras,
    match_clips,
    middles,
    placement,
    players,
    rejoin,
)
from . import pose_scores as registered
from .match_clips import MatchClip, MatchClips
from .players import Rows, identify, whole_shifts
from .source import FPS

VERSION = "match-players-v1"
CODE = (
    players,
    fill_boxes,
    filling,
    handedness,
    middles,
    registered,
    match_clips,
    match_cameras,
    rejoin,
)
Work = Callable[[MatchClip, Path], Row]


def found_by_the_views(clip: MatchClip, join: rejoin.Join) -> Rows:
    """[player,view,own frame] rows of the match, before and after names are repaired."""
    _, scores = registered.joint_scores(p.model_identity for p in clip.views.poses)
    first = identify(clip.views, clip.view_frame, clip.per_side, join)
    named = handedness.consistent(
        clip.views, first, whole_shifts(clip.view_frame), handedness.Rule(scores.torso)
    )
    again = identify(named.views, clip.view_frame, clip.per_side, join, first)
    return filling.together(first, again)


def draw(clip: MatchClip, path: Path) -> Row:
    """The file of ``fill_boxes``, for ``match_poses drawn``."""
    tracks: list[Row] = []
    drawn = fill_boxes.draw(
        clip.views,
        found_by_the_views(clip, rejoin.joining(tracks, FPS)),
        whole_shifts(clip.view_frame),
        fill_boxes.RULE,
    )
    # The pose model reads the videos, which are off the cameras by their motion.
    drawn["boxes"] = match_cameras.corners(
        clip.motion.filmed, drawn["view"], drawn["frame"], drawn["boxes"]
    )
    known = fill_boxes.known(clip.pictures, fill_boxes.KNOWN)
    np.savez(path, allow_pickle=False, **drawn, **known)
    return dict(
        drawn=[int((drawn["player"] == p).sum()) for p in range(sum(clip.per_side))],
        left_out=tracks,
    )


def held(drawn: filling.Drawn, clip: MatchClip) -> filling.Drawn:
    """What was read in the videos, in the pixels of the cameras."""
    move, at = clip.motion.held, (drawn.view, drawn.frame)
    keypoints = drawn.keypoints.copy()
    keypoints[..., :2] = move(*at, keypoints[..., :2])
    boxes = match_cameras.corners(move, *at, drawn.boxes)
    return replace(drawn, boxes=boxes, keypoints=keypoints)


def vanished(
    first: Rows, last: Rows, view_frame: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """[player,frame of cam0]: in two views of the match ``first``, in none of ``last``.

    Both are detections [player,view,own frame], -1 when absent.
    """
    there = players.reading(first >= 0, view_frame).sum(1) >= 2
    result: NDArray[np.bool_] = there & ~players.reading(last >= 0, view_frame).any(1)
    return result


def spans(marked: NDArray[np.bool_]) -> list[Row]:
    """The first and the last frame of every run of a player [player,frame]."""
    edge = np.diff(np.pad(marked.astype(np.int8), ((0, 0), (1, 1))))
    begins, ends = np.argwhere(edge == 1), np.argwhere(edge == -1)
    return [
        dict(player=int(p), frames=[int(a), int(b) - 1])
        for (p, a), (_, b) in zip(begins, ends, strict=True)
    ]


def locate(clip: MatchClip, path: Path, fills: filling.DrawnFiles) -> Row:
    """The file of ``players``, so that the stages after it can read a match too."""
    tracks: list[Row] = []
    join = rejoin.joining(tracks, FPS)
    first = identify(clip.views, clip.view_frame, clip.per_side, join)
    result = players.locate(
        clip.views,
        first,
        clip.view_frame,
        clip.per_side,
        fills=held(fills.read(clip.name), clip),
        continued=True,
    )
    players.save_tracked(path, result, players.select_views(result))
    valid = result.people.skeleton.valid[result.order]
    gone = vanished(first, result.rows, clip.view_frame)
    return dict(
        frames=clip.views.source.num_frames,
        located=valid.any(-1).sum(1).tolist(),
        undecided=result.undecided.sum(1).tolist(),
        folded=result.folded.sum(1).tolist(),
        disputed=result.disputed.sum((1, 2)).tolist(),
        middles=[int(m.valid.sum()) for m in result.middles],
        filled=result.filled.sum(1).tolist(),
        vanished=gone.sum(1).tolist(),
        vanished_frames=spans(gone),
        left_out=tracks,
    )


def one(
    clips: MatchClips, work: Work, output: Path, name: str
) -> tuple[set[tuple[str, str]], Row | str]:
    """The pose models and crops of one clip, and its row or why it failed."""
    clip = clips.read(name)
    poses = clip.views.poses
    # Without registered scores no clip can pass.
    model, _ = registered.joint_scores(p.model_identity for p in poses)
    used = {(model, p.preprocessing_identity) for p in poses}
    path = output / f"{name}.npz"
    try:
        found = work(clip, path)
    except ValueError as error:
        print("FAILED", f"{name}: {error}", flush=True)
        return used, f"{name}: {error}"
    print(name, *(f"{k}={v}" for k, v in found.items()), flush=True)
    digests = dict(
        sha256=file_sha256(path), observations_sha256=clip.observations_sha256
    )
    return used, dict(clip=name, per_side=clip.per_side, **digests, **found)


def write(
    clips: MatchClips,
    names: Sequence[str],
    output: Path,
    work: Work,
    record: Row,
    jobs: int = 1,
) -> None:
    """``jobs`` processes share the clips. The result does not depend on them."""
    rows: list[Row] = []
    failed: list[str] = []
    used: set[tuple[str, str]] = set()
    with (
        publish(output) as pending,
        ProcessPoolExecutor(jobs, get_context("spawn")) as pool,
    ):
        each = partial(one, clips, work, pending)
        done: Iterable[tuple[set[tuple[str, str]], Row | str]] = (
            map(each, names) if jobs == 1 else pool.map(each, names)
        )
        for models, found in done:
            used |= models
            # One run names every clip that needs a look. None is left out.
            if isinstance(found, str):
                failed.append(found)
            else:
                rows.append(found)
        if failed:
            raise ValueError("Failed clips: " + "; ".join(failed))
        if len(used) != 1:
            raise ValueError("Expected one pose model and one crop for all the clips")
        ((model, crop),) = used
        _, scores = registered.joint_scores([model])
        save_json(
            dict(
                **record,
                **clips.provenance(),
                model_identity=model,
                preprocessing_identity=crop,
                joint_scores=asdict(scores),
                left_right_rule=asdict(handedness.Rule(scores.torso)),
                box_rule=asdict(fill_boxes.RULE),
                rejoin_rule=asdict(rejoin.RULE),
                code_sha256=[file_sha256(Path(str(m.__file__))) for m in CODE]
                + [file_sha256(Path(__file__))],
                clips=rows,
            ),
            pending / "manifest.json",
        )


def fills_of(clips: MatchClips, boxes: Path, drawn: Path) -> filling.DrawnFiles:
    """The skeletons read in ``boxes``, which were drawn from what ``clips`` holds."""
    fills = filling.DrawnFiles(drawn)
    manifest = boxes / "manifest.json"
    if fills.made["boxes"]["sha256"] != file_sha256(manifest):
        raise ValueError(f"{drawn}: read in other boxes than {boxes}")
    clips.same(boxes)
    return fills


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("boxes", "players", "placed"))
    match_clips.add_arguments(parser)
    parser.add_argument("--boxes", type=Path, help="players: from the stage boxes")
    parser.add_argument("--fills", type=Path, help="players: from match_poses drawn")
    parser.add_argument("--players", type=Path, help="placed: from the stage players")
    parser.add_argument("--bodies", type=Path, help="placed: from match_poses bodies")
    parser.add_argument("--balls", type=Path, help="placed: from match_ball")
    parser.add_argument("--external", type=Path, default=PROJECT_ROOT / "third_party")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1, help="boxes and players")
    args = parser.parse_args()
    needed = dict(
        boxes=[], players=["boxes", "fills"], placed=["players", "bodies", "balls"]
    )[args.stage]
    for name in ("boxes", "fills", "players", "bodies", "balls"):
        if (getattr(args, name) is not None) != (name in needed):
            parser.error(f"{args.stage} needs exactly {needed}")
    if args.stage == "placed" and args.jobs != 1:
        parser.error("placed runs in one process")
    clips = match_clips.from_arguments(args)
    names = clips.select(args.clip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.stage == "boxes":
        made = dict(version=fill_boxes.VERSION)
        write(clips, names, args.output, draw, made, args.jobs)
        return
    if args.stage == "placed":
        for stage in (args.players, args.balls):
            clips.same(stage)
        placement.build(
            clips,
            args.players,
            args.players,
            args.bodies,
            args.balls,
            names,
            placement.cpu_geometry(
                args.output.parent, args.external, PROJECT_ROOT / "ckpt"
            ),
            args.output,
            VERSION,
        )
        return
    fills = fills_of(clips, args.boxes, args.fills)
    used = dict(sha256=fills.sha256, rule=asdict(filling.RULE), made=fills.made)
    write(
        clips,
        names,
        args.output,
        partial(locate, fills=fills),
        dict(version=VERSION, centre_rule=asdict(middles.CENTRE), fills=used),
        args.jobs,
    )


if __name__ == "__main__":
    main()

"""Tile sheets for every item that a person or an AI decides from the videos.

``render`` reads a proposal of ``propose.py`` and the clip videos. One item is one
question: in which frame does the ball leave the hand, or what is the last contact.
All tile numbers are cam0 clip frames, whichever camera is shown.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.io import load_json, save_json

from .lens import Array
from .sheets import Layout, follow_ball, read_frames, save, sheet
from .source import CAMERAS, Clip, load

NEAR = 8
WIDE = range(-36, 33, 3)
# After the contact ever sparser: does anybody play on?
END = (*range(-4, 7), 10, 16, 24, 34, 46, 60, 80)
RELEASE_M = 0.85
WIDE_M = 2.4
END_M = 3.0
HAND_DECAY = 0.85  # going back in time, the hand that lifts the ball is ever slower
# Behind the server's free hand, or in front of a server at +Y.
RELEASE_CAMERA = {-1: "cam1", 1: "cam2"}


@dataclass(frozen=True)
class View:
    """One camera of one clip. ``frames`` are its own frames for cam0 frames."""

    camera: str
    scale: float  # pixels per metre at the place of interest
    uv: Array  # own frames
    frames: Array  # (F,)

    def own(self, base: Sequence[int]) -> list[int]:
        found = np.rint(self.frames[list(base)]).astype(int)
        return [int(f) for f in np.clip(found, 0, len(self.uv) - 1)]


def view_of(
    clip: Clip, camera: str, frames: Array, calibration: dict[str, Any], near: Array
) -> View:
    fit = calibration[camera]
    distance = float(np.linalg.norm(np.subtract(fit["center"], near)))
    index = CAMERAS.index(camera)
    return View(camera, fit["K"][0][0] / distance, clip.uv[index], frames[index])


def hand_centres(view: View, own: Sequence[int]) -> Array:
    """Follow the ball. Before it is first seen, the hand that lifts it."""
    low, high = max(0, min(own) - 5), max(own) + 6
    part = view.uv[low:high]
    centres = follow_ball(part)
    first = int(np.flatnonzero(np.isfinite(part).all(1))[0])
    speed = max(0.0, float(np.median(-np.diff(centres[first : first + 6, 1]))))
    drop = speed * np.cumsum(HAND_DECAY ** np.arange(first))
    centres[:first, 1] += drop[::-1]
    picked: Array = centres[np.subtract(own, low)]
    return picked


def release_sheets(
    view: View, frames: int, centre: int, serve: int
) -> Iterator[tuple[str, list[int], Array, Layout]]:
    near = [f for f in range(centre - NEAR, centre + NEAR + 1) if 0 <= f < serve]
    side = int(np.clip(RELEASE_M * view.scale, 90, 300))
    ball = hand_centres(view, view.own(near))
    yield "near", near, ball + [0, 0.12 * side], Layout(side)
    wide = [f for f in (centre + d for d in WIDE) if 0 <= f < min(serve, frames)]
    side = int(np.clip(WIDE_M * view.scale, 150, 500))
    path = hand_centres(view, view.own(wide))
    middle = np.nanmedian(path, axis=0) + [0, 0.1 * side]
    yield "wide", wide, np.repeat(middle[None], len(wide), 0), Layout(side, 200, 8)


def end_frames(frame: int, frames: int) -> list[int]:
    return [frame + d for d in END if 0 <= frame + d < frames]


def end_sheet(view: View, shown: list[int]) -> tuple[list[int], Array, Layout]:
    side = int(np.clip(END_M * view.scale, 180, 420))
    return shown, follow_ball(view.uv)[view.own(shown)], Layout(side)


def write(
    path: Path, video: Path, view: View, frames: list[int], centres: Array, layout: Any
) -> dict[str, Any]:
    own = view.own(frames)
    images = read_frames(video, own)
    picture = sheet([images[f] for f in own], centres, [str(f) for f in frames], layout)
    return dict(
        file=path.name, camera=view.camera, **save(path, picture, frames, layout)
    )


def render(
    root: Path,
    balls: Path,
    proposal: Path,
    output: Path,
    centres: dict[str, int],
    also: dict[str, str],
) -> None:
    """Write the sheets. An item that has its JSON file is not made again.

    ``centres`` sets the middle of a toss that the ball path does not give.
    ``also`` names a second camera for a toss whose hand the first one cannot see.
    """
    calibration = load_json(balls / "calibration.json")
    points = load_json(proposal / "points.json")
    events = load_json(proposal / "events.json")
    clips = {c.name: c for c in load(root)}
    output.mkdir(parents=True, exist_ok=True)
    for row in points:
        key = f"{row['clip'].replace('/', '-')}-{row['point']}"
        target = output / f"{key}.json"
        if target.exists():
            continue  # resume
        clip = clips[row["clip"]]
        fits = calibration[clip.recording]
        with np.load(balls / f"{row['clip'].replace('/', '-')}.npz") as data:
            frames = data["view_frame"][0]
        count = frames.shape[1]
        contacts = {e["id"]: e for e in events[row["clip"]]}
        serve = contacts[row["serve_id"]]["position_m"]
        sheets = {}

        def media(camera: str, clip: Clip = clip) -> Path:
            path: Path = clip.media[CAMERAS.index(camera)].verify()
            return path

        view = view_of(
            clip, RELEASE_CAMERA[1 if serve[1] > 0 else -1], frames, fits, serve
        )
        centre = centres.get(key, row["release"]["frame"])
        if centre is None:
            raise ValueError(f"{key}: give the middle of the toss")
        for name, shown, where, layout in release_sheets(
            view, count, centre, row["serve_frame"] - 2
        ):
            path = output / f"{key}-{name}.jpg"
            sheets[name] = write(path, media(view.camera), view, shown, where, layout)
        if key in also:
            view = view_of(clip, also[key], frames, fits, serve)
            _, shown, where, layout = next(
                release_sheets(view, count, centre, row["serve_frame"] - 2)
            )
            path = output / f"{key}-other.jpg"
            media_file = media(view.camera)
            sheets["other"] = write(path, media_file, view, shown, where, layout)
        last = [e for e in contacts.values() if e["point"] == row["point"]][-1]
        place = last["position_m"] or [0.0, 0.0, 0.0]
        shown = end_frames(row["end_frame"], count)
        views = [view_of(clip, c, frames, fits, place) for c in CAMERAS]
        seen = [np.isfinite(v.uv[v.own(shown[:11])]).all(1).sum() for v in views]
        good = [v for v, n in zip(views, seen, strict=True) if n >= 0.8 * max(seen)]
        view = max(good, key=lambda v: v.scale)
        path = output / f"{key}-end.jpg"
        sheets["end"] = write(path, media(view.camera), view, *end_sheet(view, shown))
        save_json(dict(key=key, sheets=sheets), target)
        print(key, flush=True)


def render_plan(
    root: Path, balls: Path, output: Path, plan: dict[str, dict[str, Any]]
) -> None:
    """Sheets for the few items where the standard ones cannot answer.

    ``plan[key][sheet]`` has ``camera``, cam0 ``frames`` and ``metres`` across a tile.
    ``at`` keeps the crop where the ball is in that frame. Without ``metres`` a tile
    is the whole picture.
    """
    calibration = load_json(balls / "calibration.json")
    clips = {c.name: c for c in load(root)}
    for key, sheets in plan.items():
        name = key.rsplit("-", 1)[0]
        clip = clips[name.replace("-", "/", 1)]
        with np.load(balls / f"{name}.npz") as data:
            frames, ball = data["view_frame"][0], data["ball_3d"][0]
            valid = data["valid"][0]
        done = load_json(output / f"{key}.json")
        for kind, want in sheets.items():
            shown, camera = want["frames"], want["camera"]
            seen = np.flatnonzero(valid)
            near = ball[seen[np.abs(seen - want.get("at", shown[0])).argmin()]]
            view = view_of(clip, camera, frames, calibration[clip.recording], near)
            if want.get("metres") is None:
                layout = Layout(1920, 480, 4, 9 / 16)
                where = np.tile([960.0, 540.0], (len(shown), 1))
            else:
                layout = Layout(int(want["metres"] * view.scale), 256, 6)
                path = follow_ball(view.uv)
                follow = [want["at"]] * len(shown) if "at" in want else shown
                where = path[view.own(follow)]
            video = clip.media[CAMERAS.index(camera)].verify()
            file = output / f"{key}-{kind}.jpg"
            done["sheets"][kind] = write(file, video, view, shown, where, layout)
        save_json(done, output / f"{key}.json")
        print(key, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--balls", type=Path, required=True)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--centres", type=json.loads, default={})
    parser.add_argument("--also", type=json.loads, default={})
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    if args.plan:
        render_plan(args.root, args.balls, args.output, load_json(args.plan))
        return
    render(args.root, args.balls, args.proposal, args.output, args.centres, args.also)


if __name__ == "__main__":
    main()

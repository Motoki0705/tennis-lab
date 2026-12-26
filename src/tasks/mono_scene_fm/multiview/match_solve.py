"""CPU stage: the cameras of a match from its annotated balls and the paint of its court.

For a match without a calibration of its recording. The solver is that of the Meiji-3
rig, from the cameras of the pipeline, on pictures without a lens. The clips that are not
fitted are the check, and both halves are reported beside the cameras of the pipeline.

The clocks of the pipeline stay in use. They are solved again here only to find out
whether the new cameras would need others, which stops the stage.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..features.inputs import Row
from . import match_cameras, match_clips, paint, solve
from .lens import Array, LensCamera
from .match_clips import MatchClips
from .solve import Rig
from .source import Clip

RADIUS = (8.0, 4.0)  # px around the first cameras, then around the first solution
CLOCK_FRAMES = 0.25  # 12 cm of a ball at 30 m/s


@dataclass(frozen=True)
class Seen:
    """What the solver reads of one clip, in the pixels of the pictures."""

    clip: Clip
    stills: tuple[Any, ...]
    view_frame: Array


def look(clips: MatchClips, name: str) -> Seen:
    if clips.held is not None:
        raise ValueError("The cameras are solved from the pictures as they are")
    clip = clips.read(name)
    videos = clip.pictures.source.videos
    refs = tuple(FileRef(video.path, video.sha256) for video in videos)
    count = clip.pictures.source.num_frames
    return Seen(
        Clip(name.replace("-", "/", 1), clip.start, clips.ball(clip), refs, ()),
        tuple(paint.still(ref, count) for ref in refs),
        clip.view_frame,
    )


def measured(
    seen: Sequence[Seen], cameras: Sequence[LensCamera], radius: float
) -> paint.Paint:
    curves = [paint.curve(camera) for camera in cameras]
    return paint.Paint(
        np.stack([uv for uv, _ in curves]),
        np.stack([normal for _, normal in curves]),
        {
            s.clip.name: np.stack(
                [
                    paint.measure(image, camera, radius)
                    for image, camera in zip(s.stills, cameras, strict=True)
                ]
            )
            for s in seen
        },
    )


def solved(
    seen: Sequence[Seen], start: Sequence[LensCamera]
) -> tuple[Rig, dict[str, Any]]:
    names = [s.clip.name for s in seen]
    (recording,) = {s.clip.recording for s in seen}
    cameras = tuple(start)
    for radius in RADIUS:
        lines = measured(seen, cameras, radius).pool(names)
        rig, record = solve.fit(
            [s.clip for s in seen], {recording: lines}, cameras, fixed_lenses=True
        )
        cameras = rig.cameras
    return rig, record | dict(paint_samples=[len(world) for world, _, _ in lines])


def quality(seen: Sequence[Seen], cameras: Sequence[LensCamera], rig: Rig) -> Row:
    """Per camera: the ball predicted from the other views, and the paint, in px."""
    balls = [
        solve.leave_one_out(
            cameras, solve.aligned(Rig(tuple(cameras), rig.clocks), s.clip)
        )
        for s in seen
    ]
    offsets = np.stack(list(measured(seen, cameras, RADIUS[0]).offset.values()))

    def percentiles(values: Array) -> list[float]:
        sizes = np.abs(values)
        return [round(float(np.nanpercentile(sizes, q)), 3) for q in (50, 95)]

    views = range(len(cameras))
    return dict(
        ball_px=[percentiles(np.concatenate(balls)[:, v]) for v in views],
        paint_px=[percentiles(offsets[:, v]) for v in views],
    )


def clock_difference(seen: Sequence[Seen], rig: Rig) -> float:
    """The largest frame difference between the solved clocks and those in use."""
    return max(float(np.nanmax(np.abs(rig.times(s.clip) - s.view_frame))) for s in seen)


def solution(
    fitted: Sequence[Seen], held: Sequence[Seen], start: Sequence[LensCamera]
) -> Row:
    if {s.clip.name for s in fitted} & {s.clip.name for s in held}:
        raise ValueError("A fitted clip cannot check the cameras")
    rig, record = solved(fitted, start)
    frames = clock_difference([*fitted, *held], rig)
    if frames > CLOCK_FRAMES:
        raise ValueError(
            f"The solved cameras need clocks that are {frames:.2f} frames off"
        )
    ends = {s.clip.name: s.clip.uv.shape[1] - 1 for s in (*fitted, *held)}
    still = [[0.0, 0.0], [0.0, 0.0]]
    return dict(
        cameras=[c.pinhole for c in rig.cameras],
        # Nobody has measured the motion of these pictures yet.
        off={
            name.split("/")[1]: [dict(frame=[0, end], px=still)] * len(rig.cameras)
            for name, end in ends.items()
        },
        report=dict(
            solver=record,
            clock_difference_frames=frames,
            fitted=dict(
                clips=[s.clip.name for s in fitted],
                before=quality(fitted, start, rig),
                after=quality(fitted, rig.cameras, rig),
            ),
            held_out=dict(
                clips=[s.clip.name for s in held],
                before=quality(held, start, rig),
                after=quality(held, rig.cameras, rig),
            ),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    match_clips.add_arguments(parser)
    parser.add_argument(
        "--fit", action="append", required=True, help="a clip that is fitted"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    clips = match_clips.from_arguments(args)
    fit = clips.select(args.fit)
    names = [n for n in clips.select(args.clip) if n not in fit]
    start = [LensCamera(c, "radial", (0.0, 0.0)) for c in clips.cameras(fit[0])]
    found = solution(
        [look(clips, n) for n in fit],
        [look(clips, n) for n in names],
        start,
    )
    print(found["report"])
    save_json(
        match_cameras.document(
            clips.match.layout.match_id,
            clips.read(fit[0]).pictures.source.size,
            found["cameras"],
            found["off"],
            dict(
                solved=found["report"],
                motion=None,
                videos_sha256=clips.sha256,
                code_sha256=[file_sha256(Path(str(m.__file__))) for m in (solve, paint)]
                + [file_sha256(Path(__file__))],
            ),
        ),
        args.output,
    )


if __name__ == "__main__":
    main()

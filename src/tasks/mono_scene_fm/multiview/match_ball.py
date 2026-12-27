"""CPU stage: the annotated ball of a match in 3D, in the form of ``ball3d``.

Only the balls that somebody saw are used, at the instants of the first camera. The
rules are those of the Meiji-3 ball. The other bases are read between these instants.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json

from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import Arrays
from . import ball3d, match_cameras, match_clips
from .inspect_match import ball_arrays
from .lens import LensCamera
from .match_clips import MatchClip, MatchClips
from .solve import resample

VERSION = "match-ball3d-v1"


def locate(clip: MatchClip, ball: np.ndarray) -> Arrays:
    """``ball`` [view, own frame, 2] on the cameras of the clip."""
    free = [LensCamera(c, "radial", (0.0, 0.0)) for c in clip.views.cameras]
    uv = np.stack([resample(p, t) for p, t in zip(ball, clip.view_frame, strict=True)])
    result, error = ball3d.located(free, uv)
    scene = dict(ball_3d=result.positions, ball_3d_valid=result.valid)
    return ball_arrays(
        scene, result.inliers, error.astype(np.float32), clip.clock
    ) | dict(reason=result.reasons, observed=np.isfinite(uv).all(-1))


def build(clips: MatchClips, names: Sequence[str], output: Path) -> None:
    rows: list[Row] = []
    with publish(output) as pending:
        for name in names:
            clip = clips.read(name)
            arrays = locate(clip, clips.ball(clip))
            path = pending / f"{name}.npz"
            np.savez(path, allow_pickle=False, **arrays)
            valid = arrays["valid"][0]
            error = arrays["reprojection_px"][0][:, valid]
            rows.append(
                dict(
                    clip=name,
                    sha256=file_sha256(path),
                    frames=len(valid),
                    valid=int(valid.sum()),
                    error_px=np.nanmedian(error, 1).round(3).tolist(),
                )
            )
            print(name, rows[-1]["valid"], rows[-1]["error_px"], flush=True)
        save_json(
            dict(
                version=VERSION,
                **clips.provenance(),
                settings=asdict(ball3d.CONFIG),
                code_sha256=[
                    file_sha256(Path(str(m.__file__)))
                    for m in (ball3d, match_cameras, match_clips)
                ]
                + [file_sha256(Path(__file__))],
                clips=rows,
            ),
            pending / "manifest.json",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    match_clips.add_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    clips = match_clips.from_arguments(args)
    build(clips, clips.select(args.clip), args.output)


if __name__ == "__main__":
    main()

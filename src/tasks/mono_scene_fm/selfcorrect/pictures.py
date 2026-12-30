"""The frames that the registered sampler has drawn, as movies to look at.

They are of the views that ``movies`` shows, by the rule that E035.md fixed before the
first score. The estimates of the sampler are drawn again from their files: the frames
that the encoder has read, before the compression of the movie.

The movies show the players, so they never go among the outputs of a job: those are sent
to Drive.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import torch
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import json_object
from src.utils.io import load_json
from src.utils.video.writer import save_video_rgb

from ..allmatch.tables import file_of
from ..evaluation.metrics import PRIMARY
from ..features.inputs import Row
from ..training.data import Example
from . import estimates
from .config import NAME
from .geometry import Camera, physical
from .network import present
from .objective import Redraw, on_court
from .run import Parts
from .schedule import drawing_steps
from .score import REGISTERED, films_of
from .tables import to_show

QUALITY = 20  # of x264


def to_look_at(evaluation: Path, run: str) -> set[str]:
    """The files of the views with the largest, the middle and the smallest main errors
    of the registered sampler, in the ``evaluation`` of the weights of ``run``.

    ``movies`` chooses by the errors of ``tables``, which are the same but for rounding.
    """
    summary = json_object((evaluation / "summary.json").read_bytes(), "summary")
    if summary["experiment"] != NAME or summary["source_run"] != run:
        raise ValueError(f"{evaluation}: not an evaluation of {run}")
    files = set()
    for part in summary["result"][REGISTERED.name]:
        views = load_json(evaluation / REGISTERED.name / part / "views.json")
        rows = [v | dict(condition=NAME, worst=dict.fromkeys(PRIMARY)) for v in views]
        shown = to_show(rows, NAME)
        files |= {file_of(view) for own in shown.values() for view in own}
    return files


def draw_again(
    sets: Mapping[str, Sequence[Example]],
    parts: Parts,
    draw: Redraw,
    device: torch.device,
    seen: Path,
    output: Path,
) -> Row:
    """One movie for each drawing of each view. ``seen`` has the estimates of the views,
    by set. ``draw`` gives the frames, and not their features."""
    result: Row = {}
    drawing = drawing_steps(REGISTERED.steps, REGISTERED.drawings)

    def write(drawn: Tensor, path: Path) -> int:
        save_video_rgb(drawn.cpu().numpy(), path, crf=QUALITY)
        return path.stat().st_size

    for part, examples in sets.items():
        with (
            closing(films_of(examples, parts, True)) as films,
            ThreadPoolExecutor(len(drawing)) as writers,
        ):
            for e, frames in zip(examples, films, strict=True):
                assert frames is not None
                its = estimates.load(seen / part / f"{e.name}.npz")
                K, R, t = (
                    torch.as_tensor(e.table[k], dtype=torch.float32, device=device)
                    for k in "KRt"
                )
                camera = Camera(K, R, t.flatten())
                sizes = {}
                for step in drawing:
                    scene = on_court(its.scenes[step - 1], present(its.slots))
                    drawn = draw(physical(scene.to(device)), camera, frames, its.slots)
                    path = output / part / e.name / f"step-{step:02d}.mp4"
                    sizes[step] = writers.submit(write, drawn, path)
                # Those of one view at a time are in memory.
                files = [dict(step=k, bytes=x.result()) for k, x in sizes.items()]
                result[e.name] = dict(set=part, frames=e.frames, drawn=files)
                print("drawn", e.name, flush=True)
    return result

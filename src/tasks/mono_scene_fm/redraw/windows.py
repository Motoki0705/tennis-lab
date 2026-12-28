"""Which windows ViT-B reads the video in: their time, their seams, and what they show.

Attention grows with the square of the tokens, so shorter windows cost less. This looks at
a few training views, with the labels drawn into them. Nothing is trained, and no error of
a prediction is seen. How to read the numbers was written before they existed: ``choose``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import cached_property, partial
from itertools import pairwise
from pathlib import Path
from statistics import fmean
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..features import encoders
from ..features.backbones import Backbone, backbone
from ..features.inputs import Row
from .bench import measure, run_items
from .scene import MAGENTA
from .timing import Bench


class Setting(NamedTuple):
    size: int
    stride: int

    def __str__(self) -> str:
        return f"{self.size}/{self.stride}"


REFERENCE = Setting(64, 32)
SETTINGS = (
    REFERENCE,
    Setting(64, 48),
    Setting(48, 32),
    Setting(32, 16),
    Setting(32, 24),
    Setting(16, 8),
)
# Fixed before the job. 32 frames of our size are 21,504 tokens, the nearest to the
# 18,432 of the last stage of the training of this encoder (64 frames of 384 x 384).
ORDER = (
    Setting(32, 24),
    Setting(32, 16),
    Setting(48, 32),
    Setting(64, 48),
    Setting(16, 8),
)
DRAWN = 0.6  # drawings of a mean update
SECONDS = 2.0  # of a mean update, at most, for all of its drawings
SEAM = 1.0  # times the change from one grid to the next
WORSE = 1.25  # times the seam of ``REFERENCE``, if that is above ``SEAM`` itself
SIGNAL = 0.8  # of the contrast of the drawing with ``REFERENCE``
Classes = dict[str, Tensor]


def configured(setting: Setting) -> Backbone:
    return replace(backbone("vjepab"), chunk=setting.size, stride=setting.stride)


def work(setting: Setting, frames: int) -> list[float]:
    """Attention, everything else that has tokens, and the calls, in 1,000 tokens."""
    sizes = [
        (end - start + 1) // 2 * 28 * 48 / 1000
        for start, end, _, _ in encoders.video_windows(configured(setting), frames)
    ]
    return [sum(n * n for n in sizes), sum(sizes), float(len(sizes))]


def cells(frames: Tensor, drawn: Tensor) -> Classes:
    """Grid cells [ceil(T/2),28,48] with a pixel of the ring, of a player, or of neither."""
    changed = (drawn != frames).any(-1)
    magenta = changed & (drawn == drawn.new_tensor(MAGENTA)).all(-1)

    def pooled(mask: Tensor) -> Tensor:
        if len(mask) % 2:
            mask = torch.cat((mask, mask[-1:]))
        return mask.view(-1, 2, 28, 16, 48, 16).any(5).any(3).any(1)

    ball = pooled(magenta)
    players = pooled(changed & ~magenta) & ~ball
    return dict(players=players, ball=ball, others=~(players | ball))


def squares(a: Tensor, b: Tensor) -> Tensor:
    """Squared distance of every cell, a few grids at a time."""
    return torch.cat(
        [
            (x.float() - y.float()).square().sum(-1)
            for x, y in zip(a.split(16), b.split(16), strict=True)
        ]
    )


def cosines(a: Tensor, b: Tensor) -> Tensor:
    return torch.cat(
        [
            torch.nn.functional.cosine_similarity(x.float(), y.float(), dim=-1)
            for x, y in zip(a.split(16), b.split(16), strict=True)
        ]
    )


def auc(inside: Tensor, outside: Tensor) -> float:
    """How often a cell of the first kind has the larger value."""
    order = torch.cat((outside, inside)).argsort(stable=True)
    ranks = torch.empty(len(order), dtype=torch.float64, device=order.device)
    ranks[order] = torch.arange(
        1, len(order) + 1, dtype=torch.float64, device=order.device
    )
    n, m = len(inside), len(outside)
    return float((ranks[m:].sum() - n * (n + 1) / 2) / (n * m))


class Seen(NamedTuple):
    """The windows of one video, whole, and the grid that is kept of them."""

    parts: list[tuple[int, int, int, int]]
    windows: list[Tensor]
    grid: Tensor


def look(config: Backbone, model: Any, frames: Tensor) -> Seen:
    parts = encoders.video_windows(config, len(frames))
    windows = [encoders.forward(config, model, frames[i:j]) for i, j, _, _ in parts]
    kept = [
        w[(left - i) // 2 : (right - i + 1) // 2]
        for w, (i, _, left, right) in zip(windows, parts, strict=True)
    ]
    return Seen(parts, windows, torch.cat(kept))


def seams(seen: Seen, classes: Classes) -> Row:
    """Where one window hands over to the next, against the change of a single grid.

    ``apart``: the two windows for the same time. ``step``: from the last grid of the one
    to the first of the other. Both over the change from one grid to the next in the same
    window, as root mean squares of the cells of a kind. 0 and 1 would leave no trace.
    """
    sums: dict[str, list[float]] = {name: [0.0] * 4 for name in classes}
    count = 0
    whole = [
        (part, window)
        for part, window in zip(seen.parts, seen.windows, strict=True)
        if part[1] - part[0] > 1  # the single last frame has no neighbour
    ]
    for (old, a), (new, b) in pairwise(whole):
        at = new[2] // 2  # the first grid that is taken from the new window
        i, j = at - old[0] // 2, at - new[0] // 2
        before = torch.stack((a[i - 1], b[j - 1]))
        after = torch.stack((a[i], b[j]))
        apart = squares(torch.stack((a[i - 1], a[i])), torch.stack((b[j - 1], b[j])))
        change = squares(before, after)
        step = squares(a[i - 1][None], b[j][None])
        count += 1
        for name, mask in classes.items():
            here = mask[at - 1] | mask[at]
            for k, value in enumerate(
                (apart.mean(0)[here], step[0][here], change.mean(0)[here])
            ):
                sums[name][k] += float(value.sum())
            sums[name][3] += int(here.sum())
    return dict(
        seams=count,
        **{
            name: dict(apart=(d / n) ** 0.5, step=(s / n) ** 0.5, cells=int(k))
            for name, (d, s, n, k) in sums.items()
            if k and n
        },
    )


def signal(clean: Tensor, drawn: Tensor, classes: Classes) -> Row:
    """How far the drawing moves the cells it covers, against all of the others."""
    moved = squares(drawn, clean)
    others = moved[classes["others"]]
    base = float(others.mean()) ** 0.5
    found: Row = dict(others=dict(rms=base, cells=len(others)))
    for name in ("players", "ball"):
        here = moved[classes[name]]
        if len(here):
            rms = float(here.mean()) ** 0.5
            found[name] = dict(
                rms=rms, contrast=rms / base, auc=auc(here, others), cells=len(here)
            )
    return found


def nearness(grid: Tensor, reference: Tensor, classes: Classes) -> Row:
    """To ``REFERENCE``, which is not the truth: its own windows differ as well."""
    cos, apart = cosines(grid, reference), squares(grid, reference)
    centre = reference.float().mean((0, 1, 2))
    spread = squares(reference, centre.expand_as(reference))
    return {
        name: dict(
            cos=float(cos[mask].mean()),
            cos_p05=float(cos[mask].float().sort().values[int(mask.sum()) // 20]),
            unexplained=float(apart[mask].sum() / spread[mask].sum()),
        )
        for name, mask in classes.items()
        if mask.any()
    }


def fitted(rows: Sequence[tuple[Setting, int, float]]) -> tuple[Any, float]:
    """Seconds of any clip in any windows, and the largest relative miss of the fit."""
    x = np.array([work(setting, frames) for setting, frames, _ in rows])
    y = np.array([seconds for _, _, seconds in rows])
    weights = np.linalg.lstsq(x / y[:, None], np.ones(len(y)), rcond=None)[0]
    return weights, float(np.abs(x @ weights / y - 1).max())


def mean_of(rows: Sequence[Row], *path: str) -> float:
    """Every view counts the same."""
    values = []
    for row in rows:
        value: Any = row
        for key in path:
            value = value[key]
        values.append(float(value))
    return fmean(values)


def choose(summary: dict[str, Row]) -> Row:
    """The rule, written before the job.

    The first setting of ``ORDER`` that is fast enough, that shows at least 80% of the
    contrast of the drawing that ``REFERENCE`` shows, for the players and the ball, and
    whose windows disagree at their seams by no more than the features change from one grid
    to the next, on the players and the ball. If ``REFERENCE`` itself disagrees by more,
    1.25 times its value is allowed. If none passes, nobody is chosen here.
    """
    reference = summary[str(REFERENCE)]
    seam = {
        kind: max(SEAM, WORSE * reference["seam_apart"][kind])
        for kind in ("players", "ball")
    }
    verdicts: dict[str, Row] = {}
    for setting in ORDER:
        found = summary[str(setting)]
        verdicts[str(setting)] = dict(
            fast=found["seconds_per_update"] <= SECONDS,
            shows=all(
                found["contrast"][k] >= SIGNAL * reference["contrast"][k] for k in seam
            ),
            seamless=all(found["seam_apart"][k] <= seam[k] for k in seam),
        )
    passed = [name for name, verdict in verdicts.items() if all(verdict.values())]
    return dict(chosen=passed[0] if passed else None, verdicts=verdicts, seam=seam)


class Windows:
    def __init__(self, bench: Bench):
        self.bench = bench
        train: list[Row] = bench.train

        def middle(match: str) -> Row:
            rows = [r for r in train if r["match"] == match]
            found: Row = rows[len(rows) // 2]
            return found

        # The shortest, one of the middle and the longest with four, and two more matches.
        self.lengths = [r["frames"] for r in train]
        bench.rows = {
            "shortest": bench.rows["shortest"],
            "middle": bench.rows["middle"],
            "match_001": middle("match_001"),
            "match_002": middle("match_002"),
            "longest_doubles": bench.rows["longest_doubles"],
        }

    @cached_property
    def model(self) -> Any:
        return self.bench.encoder

    def view(self, name: str) -> tuple[Tensor, Tensor, Classes, float]:
        """The clean frames, the drawn ones, what was drawn where, and its seconds."""
        frames = self.bench.frames(name)
        scene, camera, slots = self.bench.scene(name)
        draw = partial(self.bench.redraw.draw, scene, camera, frames, slots)
        seconds = float(measure(draw, 2)["seconds"])
        drawn = draw()
        return frames, drawn, cells(frames, drawn), seconds

    def encode(self, config: Backbone, frames: Tensor) -> Tensor:
        """As ``Redraw.encode``, in the windows of ``config``."""
        grid, _ = encoders.encode_video(
            config,
            len(frames),
            lambda i, j: encoders.forward(config, self.model, frames[i:j]),
            device=frames.device,
            seams=False,
        )
        return grid

    def compare(self) -> Row:
        rows: dict[str, dict[str, Row]] = {str(s): {} for s in SETTINGS}
        timed, drawing = [], []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for name, row in self.bench.rows.items():
                frames, drawn, classes, seconds = self.view(name)
                drawing.append(seconds / len(frames))
                reference: tuple[Tensor, Tensor] | None = None
                for setting in SETTINGS:
                    config = configured(setting)
                    clean = look(config, self.model, frames)
                    other = look(config, self.model, drawn)
                    if reference is None:
                        reference = clean.grid, other.grid

                    def encode(
                        config: Backbone = config, frames: Tensor = frames
                    ) -> Tensor:
                        return self.encode(config, frames)

                    cost = measure(encode, 2)
                    timed.append((setting, len(frames), float(cost["seconds"])))
                    rows[str(setting)][name] = dict(
                        frames=len(frames),
                        players=2 * row["players_per_side"],
                        windows=len(clean.parts),
                        seconds=cost["seconds"],
                        peak_allocated=cost.get("peak_allocated"),
                        seams=seams(clean, classes),
                        signal=signal(clean.grid, other.grid, classes),
                        nearness=nearness(clean.grid, reference[0], classes),
                        nearness_of_drawing=nearness(other.grid, reference[1], classes),
                    )
                    del clean, other
        weights, miss = fitted(timed)
        draw_seconds = fmean(drawing) * fmean(self.lengths)
        summary = {}
        for setting in SETTINGS:
            views = list(rows[str(setting)].values())
            handed = [v for v in views if v["seams"]["seams"]]
            encode_seconds = fmean(
                float(np.dot(work(setting, n), weights)) for n in self.lengths
            )
            summary[str(setting)] = dict(
                encode_seconds_of_a_mean_view=encode_seconds,
                draw_seconds_of_a_mean_view=draw_seconds,
                seconds_per_update=DRAWN * (encode_seconds + draw_seconds),
                seam_apart={
                    k: mean_of(handed, "seams", k, "apart") for k in ("players", "ball")
                },
                seam_step={
                    k: mean_of(handed, "seams", k, "step") for k in ("players", "ball")
                },
                contrast={
                    k: mean_of(views, "signal", k, "contrast")
                    for k in ("players", "ball")
                },
                auc={
                    k: mean_of(views, "signal", k, "auc") for k in ("players", "ball")
                },
                cos={
                    k: mean_of(views, "nearness", k, "cos")
                    for k in ("players", "ball", "others")
                },
            )
        return dict(
            views={k: r["file"] for k, r in self.bench.rows.items()},
            largest_miss_of_the_fit=miss,
            summary=summary,
            choice=choose(summary),
            rows=rows,
        )

    def speed(self) -> Row:
        """The same values sooner? One window of 64 frames, and the same frames in two."""
        frames = self.bench.frames("middle")[:64]
        model, config = self.model, backbone("vjepab")
        video = encoders.normalize(frames, 768).transpose(0, 1)
        halves = torch.stack((video[:, :32], video[:, 32:]))
        found: Row = {}

        def run(name: str, function: Callable[[], Tensor], expected: Tensor) -> None:
            result = function().reshape(expected.shape)
            found[name] = dict(
                equal=torch.equal(result, expected),
                largest_difference=float((result - expected).abs().max()),
                **measure(function),
            )

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            whole = model(video[None])
            single = torch.stack([model(h[None])[0] for h in halves])
            run("64 frames", lambda: model(video[None]), whole)
            run(
                "2 x 32 frames",
                lambda: torch.stack([model(h[None])[0] for h in halves]),
                single,
            )
            run("2 x 32 frames in a batch", lambda: model(halves), single)
            run(
                "64 frames with the preparation",
                lambda: encoders.forward(config, model, frames),
                encoders.forward(config, model, frames),
            )
            for name, backend in (
                ("flash", SDPBackend.FLASH_ATTENTION),
                ("efficient", SDPBackend.EFFICIENT_ATTENTION),
                ("cudnn", SDPBackend.CUDNN_ATTENTION),
            ):
                # The encoder opens a context of its own around its attention.
                with sdpa_kernel(backend), _keep_backend():
                    try:
                        run(f"64 frames, {name}", lambda: model(video[None]), whole)
                    except RuntimeError as error:
                        found[f"64 frames, {name}"] = dict(error=str(error)[:500])
            compiled = torch.compile(model)
            try:
                run("64 frames, compiled", lambda: compiled(video[None]), whole)
            except Exception as error:  # noqa: BLE001 - a result of its own
                found["64 frames, compiled"] = dict(error=str(error)[:500])
        return found

    def items(self) -> dict[str, Callable[[], Row]]:
        return dict(compare=self.compare, speed=self.speed)


@contextmanager
def _keep_backend() -> Iterator[None]:
    """``torch.backends.cuda.sdp_kernel()`` of the encoder allows every backend again."""
    original = torch.backends.cuda.sdp_kernel
    torch.backends.cuda.sdp_kernel = lambda *_, **__: nullcontext()
    try:
        yield
    finally:
        torch.backends.cuda.sdp_kernel = original


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("allmatch", "cache", "checkpoints", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    bench = Bench(args.allmatch, args.cache, args.checkpoints)
    failed = run_items(Windows(bench).items(), args.output)
    if failed:
        sys.exit(f"Failed: {failed}")


if __name__ == "__main__":
    main()

"""Other update rules for the same weights, 16 steps and 3 drawings. Local GPU, 9 views.

Only how the state goes on, and what is projected and drawn, changes. ``euler`` is the
registered sampler, and has to give the path that the local run 20261231-1 left (``before`` of its P1).

    ab2          u = 1.5 v[k] - 0.5 v[k-1]
    ema          u = 0.5 u[k-1] + 0.5 v[k]
    anchor       between two drawings, ball and pelvis of x_hat are those of the last step
                 that has read one
    anchor-slow  the same for the slow part only: x_hat + G(anchor - x_hat), G a Gaussian
                 of 8 frames along the video

``ab2`` and ``ema`` give out x + u / K at the end, and project the plain x_hat.

    late, spread, last   euler, but drawn after steps 13, 14, 15; 5, 10, 15; or 15 only
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn.attention import sdpa_kernel

from src.tasks.mono_scene_fm.evaluation.body import Body
from src.tasks.mono_scene_fm.features.store import example_key
from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.redraw.film import VERSION as FRAMES
from src.tasks.mono_scene_fm.selfcorrect import estimates, job
from src.tasks.mono_scene_fm.selfcorrect.config import load
from src.tasks.mono_scene_fm.selfcorrect.data import Grids, Views
from src.tasks.mono_scene_fm.selfcorrect.geometry import nowhere, physical, points
from src.tasks.mono_scene_fm.selfcorrect.local import Videos, chosen
from src.tasks.mono_scene_fm.selfcorrect.objective import (
    clip_of,
    each,
    estimate,
    feedback,
    noise,
)
from src.tasks.mono_scene_fm.selfcorrect.run import finished
from src.tasks.mono_scene_fm.selfcorrect.score import scene_of, shown, steadiness
from src.tasks.mono_scene_fm.training.data import Example

K, DRAWN, SEED = 16, (4, 8, 12), 0
RULES = ("ab2", "ema", "anchor", "anchor-slow")
# With the update of ``euler``, other steps after which it draws.
SCHEDULES = {"late": (13, 14, 15), "spread": (5, 10, 15), "last": (15,)}


def slowly(x: Tensor, sigma: float = 8.0) -> Tensor:
    """Along the frames of [1,F,...], with the weights of the frames that exist."""
    t = torch.arange(-32, 33, device=x.device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (t / sigma) ** 2)[None, None]
    flat = x.float().movedim(1, -1).flatten(0, -2)[:, None]
    ones = torch.ones_like(flat[:1])
    conv = torch.nn.functional.conv1d
    y = conv(flat, kernel, padding=32) / conv(ones, kernel, padding=32)
    return y[:, 0].unflatten(0, x.movedim(1, -1).shape[:-1]).movedim(-1, 1).to(x.dtype)


def placed(ahead: Scene, anchor: Scene, slow: bool) -> Scene:
    """``ahead`` with the ball and the pelvises of ``anchor``, or their slow part."""

    def one(now: Tensor, then: Tensor) -> Tensor:
        return now + slowly(then - now) if slow else then

    players = ahead.players.clone()
    players[..., :3] = one(ahead.players[..., :3], anchor.players[..., :3])
    return Scene(one(ahead.ball, anchor.ball), players, ahead.static)


@torch.no_grad()
def sample(network, fk, clip, frames: int, redraw, pictures: Tensor, rule: str):
    """As ``selfcorrect.sampler.sample``, by default drawn after steps 4, 8 and 12."""
    device = clip.features.device
    rng = torch.Generator(device=device).manual_seed(SEED)
    autocast = torch.autocast(device.type, torch.bfloat16)
    state = noise(1, frames, clip.stats.mean.players.shape[0], rng)
    with autocast:
        video = network.video(clip.features)
    now = drawn = picture = before = used = anchor = None
    raw, seen_all = [], []
    for k in range(1, K + 1):
        s = (k - 1) / K
        times = torch.tensor([s], device=device)
        with autocast:
            found = None
            if now is not None:
                start = nowhere(now) if drawn is None else drawn
                pics = {} if picture is None else {0: picture}
                found = feedback(network, video, now, start, [s], pics)
            v, _ = network(
                state,
                times,
                video,
                clip.slots,
                geometry=None if found is None else found.geometry,
                redrawn=None if found is None else found.redrawn,
            )
        read, picture = picture is not None, None
        ahead = estimate(state, v, times)
        raw.append(Scene(*(x[0].cpu() for x in clip.stats.decode(ahead))))
        if rule.startswith("anchor"):
            if read:
                anchor = ahead
            elif anchor is not None:
                ahead = placed(ahead, anchor, rule == "anchor-slow")
                v = each(lambda a, x, left=1 - s: (a - x) / left, ahead, state)
        seen = clip.stats.decode(ahead)
        seen_all.append(Scene(*(x[0].cpu() for x in seen)))
        if k < K:
            now = points(fk, clip.camera, seen)
        if k in SCHEDULES.get(rule, DRAWN):
            drawn = now
            scene = physical(Scene(*(x[0] for x in seen)))
            picture = redraw(scene, clip.camera, pictures, clip.slots)
        u = v
        if rule == "ab2" and before is not None:
            u = each(lambda a, b: 1.5 * a - 0.5 * b, v, before)
        if rule == "ema" and used is not None:
            u = each(lambda a, b: 0.5 * a + 0.5 * b, v, used)
        before, used = v, u
        state = each(lambda x, w: x + w / K, state, u)
    end = Scene(*(x[0].cpu() for x in clip.stats.decode(state)))
    if not all(x.isfinite().all() for x in end):
        raise FloatingPointError(rule)
    return raw, seen_all, end


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--checks", type=int, default=2, help="views with euler as well"
    )
    parser.add_argument(
        "--rules", nargs="+", choices=(*RULES, *SCHEDULES), default=list(RULES)
    )
    args = parser.parse_args()
    start, device, cfg = time.monotonic(), torch.device("cuda:0"), load()
    args.output.mkdir(parents=True)
    root = args.local / "versions"
    data = Views(args.local / "inputs", frames=root / FRAMES)
    grids = Grids(data, cfg, root=root)
    network, stats, saved = finished(
        args.local / "weights/last.ckpt",
        cfg,
        data.identity(grids),
        device,
        cfg.scored_ema,
    )
    body, _ = Body.load(args.checkpoints, device)
    source = Videos(data, args.local / "videos", device)
    parts = job.parts_from(args.checkpoints, args.cache, source.film, device)
    rows = []
    for i, row in enumerate(chosen(data)):
        view = data.view(row)
        film = source.decode(row)
        e = Example(
            view.row,
            view.table,
            view.labels,
            parts.encode(film).cpu(),
            player_slots=view.slots,
        )
        clip, truth = clip_of(e.loaded(), stats, device), body(e.target())
        for rule in (*args.rules, *(("euler",) if i < args.checks else ())):
            torch.cuda.synchronize()
            began = time.monotonic()
            raw, seen, end = sample(
                network, parts.fk, clip, e.frames, parts.redraw, film, rule
            )
            seconds = time.monotonic() - began
            slots = view.slots or (True,) * 4
            end = scene_of(end, stats, slots)
            for kind, steps in (("raw", raw), ("used", seen)):
                place = args.output / "estimates" / rule / kind
                place.mkdir(parents=True, exist_ok=True)
                steps = [scene_of(x, stats, slots) for x in steps]
                estimates.save(place / f"{e.name}.npz", steps, end, slots)
            found = dict(
                rule=rule,
                view=e.name,
                clip=row["clip"],
                frames=e.frames,
                seconds=seconds,
                metrics=shown(e, truth, end, body),
                steady=steadiness(e, truth, end, body),
            )
            rows.append(found)
            print(
                rule,
                e.name,
                f"{seconds:.1f} s",
                json.dumps(found["metrics"]),
                flush=True,
            )
            (args.output / "rows.json").write_text(json.dumps(rows))
        del film
    info = dict(
        commit=job.commit(),
        training_commit=saved["commit"],
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        seed=SEED,
        steps=K,
        drawn=DRAWN,
        views=[example_key(r) for r in chosen(data)],
        seconds=time.monotonic() - start,
    )
    (args.output / "summary.json").write_text(json.dumps(info))


if __name__ == "__main__":
    with sdpa_kernel(job.BACKENDS):
        main()

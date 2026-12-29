"""A100: 3D scenes of one prepared video from E035, which sees its own estimates again.

The video, its calibration and the number of players are all that goes in. No detection is
read, and nothing corrects a scene. The pixels come from the same decoder as those of the
training. Their features are made by the encoder that also reads the drawings, with the
windows of the stored ones.

The weights are those that a finished evaluation has scored. Before the video, one view of
that evaluation is made again. If its features or its scene differ from the stored ones,
the job fails, but only after everything is saved.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor
from torch.nn.attention import sdpa_kernel

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
)
from src.utils.io import save_json

from ..allmatch.inputs import occupied
from ..features.inputs import Row, decode_video
from ..generate_dataset.inputs import Arrays
from ..models.state import Statistics
from ..models.transformer import PlayerSlots
from ..selfcorrect import job
from ..selfcorrect.config import NAME
from ..selfcorrect.data import Grids, Views
from ..selfcorrect.network import SceneNetwork
from ..selfcorrect.objective import Clip, clip_of, noise
from ..selfcorrect.order import Step
from ..selfcorrect.run import Parts, finished
from ..selfcorrect.sampler import Sample, sample
from ..selfcorrect.schedule import drawing_steps
from ..selfcorrect.scope import scope_of
from ..selfcorrect.score import REGISTERED, SEED, scene_of
from ..selfcorrect.stored import difference
from ..training.data import Example
from ..training.disk import SharedDisk, inspect, read
from ..training.saving import LAST
from .generate import compare
from .table import prepared

CHECKED = "match_001"  # the set of the view that is made again: its shortest one


class Video(NamedTuple):
    """What the model gets of the video, and nothing else."""

    pixels: np.ndarray  # uint8 F,448,768,3
    table: Arrays
    slots: PlayerSlots
    sha256: str


def open_video(directory: Path, per_side: int) -> Video:
    video, table = prepared(directory)
    row = dict(frames=len(table["k"]))
    pixels = decode_video(video.file.verify(), row, table)
    slots = occupied(dict(players_per_side=per_side))
    return Video(pixels, table, slots, video.file.sha256)


def clip_with(
    video: Video, features: Tensor, stats: Statistics, device: torch.device
) -> Clip:
    # The same way as a scored view. There is no teacher, and nothing asks for one.
    row = dict(clip="video", camera="cam0", split="val")
    example = Example(row, video.table, {}, features, player_slots=video.slots)
    clip: Clip = clip_of(example, stats, device)
    return clip


def ball_noise(
    stats: Statistics, frames: int, players: int, seed: int, device: torch.device
) -> Tensor:
    """The noise of the ball that ``sample`` starts from, in metres."""
    rng = torch.Generator(device=device).manual_seed(seed)
    start = noise(1, frames, players, rng).ball[0]
    return (start * stats.std.ball).cpu()


def scene(
    network: SceneNetwork, clip: Clip, frames: Tensor, seed: int, parts: Parts
) -> Sample:
    """With the steps and the drawings that were registered."""
    return sample(
        network,
        parts.fk,
        clip,
        len(frames),
        seed,
        REGISTERED.steps,
        drawing_steps(*REGISTERED),
        parts.redraw,
        lambda: frames,
    )


def generate(
    video: Video,
    network: SceneNetwork,
    stats: Statistics,
    parts: Parts,
    seeds: Sequence[int],
    output: Path,
    device: torch.device,
) -> Row:
    """``seedN.npz`` as in an evaluation, and ``noiseN.npy``. All seeds are kept."""
    pixels = torch.from_numpy(video.pixels).to(device)
    clip = clip_with(video, parts.encode(pixels), stats, device)
    output.mkdir(parents=True)
    hashes, seconds = {}, []
    for seed in seeds:
        start = time.monotonic()
        found = scene(network, clip, pixels, seed, parts)
        seconds.append(time.monotonic() - start)
        path = output / f"seed{seed}.npz"
        np.savez(path, **scene_of(found.scene, stats, video.slots).arrays())
        hashes[path.name] = file_sha256(path)
        first = ball_noise(stats, len(pixels), sum(video.slots), seed, device)
        np.save(output / f"noise{seed}.npy", first.numpy())
        print(path.name, f"{seconds[-1]:.1f} s", flush=True)
    return dict(
        predictions=hashes,
        sampler=REGISTERED.name,
        calls=dict(found.calls),
        seconds=seconds,
    )


def repeat(
    data: Views,
    grids: Grids,
    evaluation: Path,
    network: SceneNetwork,
    stats: Statistics,
    parts: Parts,
    disk: SharedDisk,
    device: torch.device,
) -> Row:
    """The shortest scored view: its features from its pixels, and its scene from the
    stored features, both beside what the evaluation had."""
    rows = data.scored_rows()[CHECKED]
    view = data.view(min(rows, key=lambda r: r["frames"]))
    grid = inspect(grids.find(view.row, view.table).file, disk)
    stored = read(grid)
    example = Example(
        view.row, view.table, view.labels, stored, player_slots=view.slots
    )
    with closing(parts.film([view.row])(iter([Step(0, 0, False, [])]))) as films:
        for frames in films:
            features = difference(parts.encode(frames), stored.to(device))
            clip = clip_of(example, stats, device)
            found = scene(network, clip, frames, SEED, parts)
    ours = scene_of(found.scene, stats, view.slots).arrays()
    path = evaluation / REGISTERED.name / CHECKED / f"predictions/{example.name}.npz"
    with np.load(path, allow_pickle=False) as saved:
        scenes = compare(ours, dict(saved))
    return dict(
        name=example.name,
        frames=example.frames,
        features=features,
        scene=scenes,
        passed=features["passed"] and all(x["identical"] for x in scenes.values()),
    )


def run(
    directory: Path,
    evaluation: Path,
    seeds: Sequence[int],
    output: Path,
    *,
    per_side: int,
    device: torch.device,
) -> Row:
    """``evaluation`` is runs/RUN/result-files of the job ``e035 evaluate``."""
    start = time.monotonic()
    cfg = scope_of(NAME).cfg
    record = json_object((evaluation / "summary.json").read_bytes(), "evaluation")
    if (record["experiment"], record["stage"]) != (NAME, "evaluate"):
        raise ValueError(f"Not an evaluation of {NAME}")
    if record["generation_weights"] != f"ema {cfg.scored_ema}":
        raise ValueError(f"The evaluation used {record['generation_weights']}")
    video = open_video(directory, per_side)  # what can be wrong here comes first

    trained = evaluation.parents[1] / record["source_run"] / evaluation.name
    checkpoint = FileRef(trained / LAST, record["source_sha256"]).verify()
    data, disk = Views(job.versions()), SharedDisk()
    grids = Grids(data, cfg)
    identity = data.identity(grids)
    network, stats, saved = finished(checkpoint, cfg, identity, device, cfg.scored_ema)
    parts = job.open_parts(identity, device, disk)
    about = dict(
        video_sha256=video.sha256,
        frames=len(video.pixels),
        player_slots=list(video.slots),
        evaluation=evaluation.parent.name,
        training_run=record["source_run"],
        training_commit=saved["commit"],
        checkpoint_sha256=record["source_sha256"],
        generation_weights=record["generation_weights"],
        commit=job.commit(),
        job=os.environ["LSB_JOBID"],
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "none",
        inputs="the video, its calibration and the players per side. No detection",
        postprocess="none",
        seeds=list(seeds),
    )
    with sdpa_kernel(job.BACKENDS):
        check = repeat(data, grids, evaluation, network, stats, parts, disk, device)
        print(json.dumps(check), flush=True)
        made = generate(video, network, stats, parts, seeds, output / NAME, device)
    result: Row = dict(
        about, check=check, models={NAME: made}, seconds=time.monotonic() - start
    )
    if device.type == "cuda":
        result["peak_allocated"] = torch.cuda.max_memory_allocated(device)
    save_json(result, output / "summary.json")
    if not check["passed"]:
        raise SystemExit(f"{check['name']} is not what the evaluation had: see check")
    return result

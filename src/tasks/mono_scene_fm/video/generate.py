"""A100: video features and 3D scenes of one prepared video, for recorded models.

A model is taken from a finished evaluation: its configuration, its dataset identity
and the SHA-256 of its checkpoint. The features stay in memory. ``check`` first repeats
the seed 0 prediction of one Web clip of that evaluation, from its pictures.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
)
from src.utils.io import save_json
from src.utils.paths import PROJECT_ROOT

from ..configuration.flow import FlowConfig
from ..evaluation.web import visible_only
from ..features import encoders
from ..features.backbones import Backbone, backbone
from ..features.inputs import Row, decode_video
from ..features.paths import feature_directory
from ..features.run import freeze
from ..generate_dataset.inputs import Arrays
from ..inference.euler import generate_many
from ..models.feedback import clipped_ray_centres, clipped_ray_points, ray_centre
from ..models.process import Process
from ..models.state import Statistics
from ..models.transformer import Velocity
from ..training.data import Dataset
from ..training.runner import LAST, restore
from ..web.data import feature_identity, load_web, same_backbone
from ..web.store import WebInputs
from .source import Video
from .table import SceneInputs, read_inputs

BACKBONE = "vjepa"


class Encoder:
    """The frozen video backbone, with the settings of the stored match features."""

    def __init__(self, cache: Path, commit: str):
        self.config: Backbone = backbone(BACKBONE)
        self.model, weights = encoders.load(self.config, cache)
        self.identity: Row = dict(
            **self.config.layout(),
            **weights,
            frozen=freeze(self.model),
            git_commit=commit,
            torch=str(torch.__version__),
            gpu=torch.cuda.get_device_name(0),
        )
        version = feature_directory(self.config.spec.version)
        same_backbone(self.identity, feature_identity(version))

    def __call__(self, rgb: NDArray[np.uint8]) -> Tensor:
        frames = torch.from_numpy(rgb)

        def encode(start: int, stop: int) -> Tensor:
            return encoders.forward(self.config, self.model, frames[start:stop].cuda())

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            grid, _ = encoders.encode_video(self.config, len(rgb), encode)
        return grid


def load_model(
    recorded: Path, runs: Path, commit: str, device: torch.device
) -> tuple[Velocity, Statistics, Row]:
    """``recorded`` is the directory of one experiment in a finished evaluation."""
    record = json_object((recorded / "summary.json").read_bytes(), "evaluation")
    if record["stage"] != "evaluate" or record["experiment"] != recorded.name:
        raise ValueError(f"Not an evaluation of {recorded.name}")
    cfg = FlowConfig.model_validate_json(json.dumps(record["config"]))
    if [f.version for f in cfg.features] != [backbone(BACKBONE).spec.version] or (
        not cfg.skeleton or not cfg.ball_2d or cfg.ball_version is not None
    ):
        raise ValueError(f"{recorded.name}: other inputs than vjepa, skeleton and i935")
    checkpoint = FileRef(
        runs / record["source_run"] / "result-files" / recorded.name / LAST,
        record["source_sha256"],
    ).verify()
    data = Dataset([], [], record["dataset"], cfg.features)
    model, stats, saved = restore(checkpoint, cfg, data, commit, device)
    if model.weight_source != record["generation_weights"]:
        raise ValueError("The evaluation used other weights")
    return model, stats, dict(record, training_commit=saved["commit"])


def ball_noise(cfg: FlowConfig, stats: Statistics, frames: int, seed: int) -> Tensor:
    """The noise of the ball that ``generate_many`` starts from, in metres."""
    device = stats.std.ball.device
    rng = torch.Generator(device=device).manual_seed(seed)
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        start = Process(cfg).initial(frames, rng)
    return (start.ball.float() * stats.std.ball).cpu()


def ray_limits(cfg: FlowConfig, given: SceneInputs) -> Row:
    """The limit of the ray input that this model reads, as in the evaluation."""
    camera = given.pose.camera
    if cfg.ball_ray_origin == "closest":
        views = {"video": (camera, given.balls["i935"])}
        return dict(ball_ray_points=clipped_ray_points(views))
    if cfg.ball_ray:
        return dict(ball_ray_centres=clipped_ray_centres({"video": camera}))
    return {}


def compare(ours: Arrays, saved: Arrays) -> Row:
    if ours.keys() != saved.keys():
        raise ValueError("Expected the same scene fields")
    return {
        k: dict(
            identical=x.tobytes() == saved[k].tobytes(),
            max_abs=float(np.abs(x.astype(np.float64) - saved[k]).max()),
        )
        for k, x in ours.items()
    }


class WebCheck:
    """One Web val clip: pictures to features, then the recorded prediction."""

    def __init__(self, images: Path, cfg: FlowConfig, name: str, encoder: Encoder):
        data = load_web(cfg, "val")
        (index,) = [i for i, c in enumerate(data.clips) if c.row["clip"] == name]
        clip, self.sample = data.clips[index], data.open()[index]
        reader = WebInputs(data.source.directory, images)
        grid = encoder(reader.decode(clip.row, clip.table))
        self.features = dict(
            clip=name,
            identical=bool(torch.equal(grid, self.sample.features)),
            max_abs=float((grid.float() - self.sample.features.float()).abs().max()),
        )
        self.hidden = torch.from_numpy(clip.table["hidden"])

    def repeat(self, model: Velocity, stats: Statistics, recorded: Path) -> Row:
        pose, ball = visible_only(self.sample, self.hidden)
        (scene,) = generate_many(
            model,
            stats,
            self.sample.features,
            self.sample.frames,
            [0],
            pose=pose,
            ball_2d=ball,
            player_slots=self.sample.player_slots,
        )
        path = recorded / "web_predictions" / f"{self.sample.name}.npz"
        with np.load(path, allow_pickle=False) as saved:
            return compare(scene.arrays(), dict(saved))


def generate(
    directory: Path,
    evaluation: Path,
    experiments: Sequence[str],
    seeds: Sequence[int],
    output: Path,
    *,
    cache: Path,
    device: torch.device,
    images: Path | None = None,
    check: str | None = None,
) -> Row:
    """``evaluation`` is runs/RUN/result-files with one directory per experiment."""
    start = time.monotonic()
    commit = subprocess.check_output(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    video, given = Video(directory), read_inputs(directory)
    frames = len(given.table["k"])
    rgb = decode_video(video.file.verify(), dict(frames=frames), given.table)
    runs = evaluation.parents[1]
    encoder = Encoder(cache, commit)
    features = encoder(rgb)
    web = None
    if check is not None:
        if images is None:
            raise ValueError("The check reads the Web pictures")
        summary = json_object(
            (evaluation / experiments[0] / "summary.json").read_bytes(), "evaluation"
        )
        cfg = FlowConfig.model_validate_json(json.dumps(summary["config"]))
        web = WebCheck(images, cfg, check, encoder)
    identity = encoder.identity
    del encoder
    torch.cuda.empty_cache()
    prepared = time.monotonic() - start

    models: Row = {}
    # Same attention kernels as the evaluation entry point.
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        for name in experiments:
            model, stats, record = load_model(evaluation / name, runs, commit, device)
            repeated = (
                None if web is None else web.repeat(model, stats, evaluation / name)
            )
            began = time.monotonic()
            scenes = generate_many(
                model,
                stats,
                features,
                frames,
                seeds,
                pose=given.pose,
                ball_2d=given.balls["i935"],
                player_slots=given.player_slots,
            )
            (output / name).mkdir()
            hashes = {}
            for seed, scene in zip(seeds, scenes, strict=True):
                path = output / name / f"seed{seed}.npz"
                np.savez(path, **scene.arrays())
                hashes[path.name] = file_sha256(path)
                noise = ball_noise(model.cfg, stats, frames, seed)
                np.save(output / name / f"noise{seed}.npy", noise.numpy())
            models[name] = dict(
                training_run=record["source_run"],
                training_commit=record["training_commit"],
                checkpoint_sha256=record["source_sha256"],
                seconds=time.monotonic() - began,
                predictions=hashes,
                web_check=repeated,
                **ray_limits(model.cfg, given),
            )
            print(name, json.dumps(models[name]), flush=True)
    result: Row = dict(
        video_sha256=video.file.sha256,
        inputs_sha256=file_sha256(directory / "inputs.npz"),
        evaluation=evaluation.parent.name,
        commit=commit,
        frames=frames,
        seeds=list(seeds),
        features=identity,
        web_features=None if web is None else web.features,
        ray_centre=ray_centre(given.pose.camera).tolist(),
        models=models,
        prepare_seconds=prepared,
        seconds=time.monotonic() - start,
    )
    save_json(result, output / "summary.json")
    return result

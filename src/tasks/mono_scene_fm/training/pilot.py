"""Fixed E021 pilot. Only the final EMA is eligible for the train-only diagnostic."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..configuration.experiments import experiments
from ..configuration.flow import FlowConfig
from ..features.inputs import Row
from ..generate_dataset.inputs import CAMERAS, court_rotation
from ..generate_dataset.synthetic import STRIDE
from ..generate_dataset.synthetic_views import SOURCE, VERSION, train_views
from ..inference.euler import generate
from ..models.feedback import SMPL_SHA
from ..models.state import Scene, Statistics
from ..models.transformer import Velocity
from .runner import Updater, lr_factor, order_at
from .synthetic import EMPTY_SLOTS, BallExample, empty_pose

COUNT = 2048


def config(*, ball_ray: bool = False) -> FlowConfig:
    settings = experiments()["e018-vjepa-videodrop"].model_dump()
    settings.update(
        ball_ray=ball_ray,
        width=256,
        heads=4,
        layers=4,
        updates=6000,
        warmup_updates=300,
        checkpoint_every=1000,
        validate_every=6000,
    )
    result: FlowConfig = FlowConfig.model_validate(settings)
    return result


def load(directory: Path, count: int = COUNT) -> tuple[list[BallExample], str]:
    path = directory / "manifest.json"
    digest = file_sha256(path)
    m = FileRef(path, digest).read_json()
    if (
        m["version"] != VERSION
        or m["source"] != SOURCE
        or m["count"] != count
        or m["seed"] != 42
        or sum(len(c["runs"]) for c in m["clips"]) != count
    ):
        raise ValueError("Unexpected synthetic source or interval count")
    examples = []
    for i, c in enumerate(m["clips"]):
        if c["file"] != f"clip_{i:05d}.npz":
            raise ValueError("Invalid clip order")
        with np.load(
            FileRef(directory / c["file"], c["sha256"]).verify(), allow_pickle=False
        ) as z:
            xyz, weight, cameras, points = (
                torch.from_numpy(z[key])
                for key in ("xyz", "weight", "camera", "points")
            )
        expected = torch.zeros(len(xyz), dtype=torch.bool)
        last = 0
        for run in c["runs"]:
            a, b = run["span"]
            steps, kinds = np.array(run["events"]).T
            if (
                not last <= a < b <= len(xyz)
                or steps[0] <= 0
                or (np.diff(steps) <= 0).any()
                or kinds[0] != 1
                or not np.isin(kinds, [1, 2, 3]).all()
                or b - a != steps[-1] // STRIDE + 1
            ):
                raise ValueError("Invalid contact sequence or teacher boundary")
            expected[a:b] = True
            last = b
        if not torch.equal(weight, expected) or len(cameras) != 4 or len(points) != 4:
            raise ValueError("Expected four complete views and closed intervals")
        for j, name in enumerate(CAMERAS):
            q = torch.from_numpy(court_rotation(j >= 2))
            examples.append(
                BallExample(f"{i}-{name}", xyz @ q.T, weight, cameras[j], points[j])
            )
    return examples, digest


def statistics(examples: list[BallExample]) -> Statistics:
    values = torch.cat([e.xyz[e.weight] for e in examples])
    sd, mean = torch.std_mean(values, dim=0, correction=0)
    if not (sd > 1e-6).all():
        raise ValueError("Degenerate synthetic ball statistics")
    return Statistics(
        Scene(mean, torch.zeros(4, 135), torch.zeros(4, 11)),
        Scene(sd, torch.ones(4, 135), torch.ones(4, 11)),
    )


def _restore(path: Path, cfg: FlowConfig, device: torch.device) -> Row:
    saved: Row = torch.load(path, map_location="cpu", weights_only=True)
    if (
        saved["version"] != VERSION
        or saved["source"] != SOURCE
        or saved["config"] != cfg.model_dump()
        or saved["torch"] != str(torch.__version__)
        or not 0 < saved["step"] <= cfg.updates
    ):
        raise ValueError("Incompatible pilot checkpoint")
    return saved


def check_inputs(
    dataset: Path,
    digest: str,
    data: Path,
    ball_dir: Path,
    teacher_dir: Path | None,
    ckpt: Path,
    resume: Path | None,
    *,
    ball_ray: bool = False,
) -> None:
    """CPU preflight for the pinned E021 pilot before reserving the A100."""
    FileRef(ckpt / "body_models/smplx/SMPLX_NEUTRAL.npz", SMPL_SHA).verify()
    cfg = config(ball_ray=ball_ray)
    if (cfg.updates, cfg.checkpoint_every) != (6000, 1000):
        raise ValueError("Unexpected E021 schedule")
    if load(dataset)[1] != digest:
        raise ValueError("Unexpected E021 synthetic manifest")
    # Exhaust the exact train-only reader used for scoring, including file digests.
    for _ in train_views(data, ball_dir, teacher_dir):
        pass
    if resume is not None:
        saved = _restore(resume, cfg, torch.device("cpu"))
        if (
            saved["digest"] != digest
            or saved["device"] != "cuda"
            or resume.name != f"step-{saved['step']}.pt"
        ):
            raise ValueError("Incompatible E021 checkpoint")
        if saved["step"] == cfg.updates:
            for name in ("config.json", "metrics.jsonl"):
                if not resume.with_name(name).is_file():
                    raise FileNotFoundError(resume.with_name(name))


def train(
    examples: list[BallExample],
    digest: str,
    output: Path,
    device: torch.device,
    ckpt: Path,
    *,
    cfg: FlowConfig,
    resume: Path | None = None,
) -> Path:
    if not examples or len(examples) % 4:
        raise ValueError("Expected complete synthetic camera groups")
    torch.manual_seed(cfg.seed)
    stats = statistics(examples)
    updater = Updater(
        Velocity(cfg, ckpt).to(device),
        stats.to(device),
        torch.Generator(device=device).manual_seed(cfg.seed),
    )
    assert updater.ema is not None
    start = 0
    if resume is not None:
        saved = _restore(resume, cfg, device)
        start = saved["step"]
        if (
            saved["digest"] != digest
            or saved["device"] != device.type
            or start >= cfg.updates
        ):
            raise ValueError("Cannot resume this pilot")
        updater.model.load_state_dict(saved["model"])
        updater.ema.load_state_dict(saved["ema"])
        updater.optimizer.load_state_dict(saved["optimizer"])
        updater.scheduler.load_state_dict(saved["scheduler"])
        if updater.scheduler.last_epoch != start or any(
            g["lr"] != cfg.learning_rate * lr_factor(cfg, start)
            for g in updater.optimizer.param_groups
        ):
            raise ValueError("Pilot scheduler mismatch")
        updater.rng.set_state(saved["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["dropout"], device)
        else:
            torch.set_rng_state(saved["dropout"])
        del saved
    output.mkdir(parents=True, exist_ok=False)
    save_json(
        dict(config=cfg.model_dump(), source=SOURCE, digest=digest, start=start),
        output / "config.json",
    )
    with (output / "metrics.jsonl").open("x") as log:
        for i in range(start, cfg.updates):
            clip = order_at(i, len(examples) // 4, cfg.seed)
            camera = order_at(i, 4, cfg.seed + 10000)
            row = updater.step(examples[4 * clip + camera])
            print(json.dumps(row), file=log, flush=True)
            step = i + 1
            if step % cfg.checkpoint_every and step != cfg.updates:
                continue
            checkpoint = output / f"step-{step}.pt"
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(
                dict(
                    version=VERSION,
                    source=SOURCE,
                    digest=digest,
                    config=cfg.model_dump(),
                    torch=str(torch.__version__),
                    device=device.type,
                    step=step,
                    model=updater.model.state_dict(),
                    ema=updater.ema.state_dict(),
                    optimizer=updater.optimizer.state_dict(),
                    scheduler=updater.scheduler.state_dict(),
                    rng=updater.rng.get_state(),
                    dropout=torch.cuda.get_rng_state(device)
                    if device.type == "cuda"
                    else torch.get_rng_state(),
                    mean=tuple(stats.mean),
                    std=tuple(stats.std),
                ),
                tmp,
            )
            tmp.replace(checkpoint)
    return output / f"step-{cfg.updates}.pt"


def errors(
    prediction: Tensor, xyz: Tensor, weight: Tensor, rotation: Tensor
) -> tuple[float, float]:
    if not weight.any():
        raise ValueError("Empty scoring mask")
    delta = (prediction - xyz)[weight]
    return float(delta.norm(dim=-1).mean()), float((delta @ rotation[2]).abs().mean())


def decision(ball: float, depth: float, reverse: float) -> bool:
    return ball <= 3.0 and depth <= 2.5 and reverse > 0 and ball <= 0.8 * reverse


def score(
    checkpoint: Path,
    data: Path,
    ball_dir: Path,
    device: torch.device,
    ckpt: Path,
    *,
    teacher_dir: Path | None = None,
    ball_ray: bool = False,
) -> Row:
    cfg = config(ball_ray=ball_ray)
    saved = _restore(checkpoint, cfg, device)
    if saved["step"] != cfg.updates:
        raise ValueError("Only the final EMA is eligible")
    model = Velocity(cfg, ckpt)
    model.load_state_dict(saved["ema"])
    model.weight_source = "ema"
    model.to(device).eval()
    stats = Statistics(Scene(*saved["mean"]), Scene(*saved["std"])).to(device)
    views: dict[str, dict[str, list[float]]] = {}
    for row, table, obs, teacher in train_views(data, ball_dir, teacher_dir):
        camera = torch.tensor(
            np.column_stack((table["K"], table["R"], table["t"])), dtype=torch.float32
        )
        pose = empty_pose(camera, len(obs))
        points = torch.from_numpy(obs)
        values: list[float] = []
        for detections in (points, points.flip(0)):
            prediction = generate(
                model,
                stats,
                None,
                len(obs),
                seed=0,
                pose=pose,
                ball_2d=detections,
                player_slots=EMPTY_SLOTS,
            )
            values.extend(
                errors(
                    prediction.ball,
                    torch.from_numpy(teacher["ball_3d"]),
                    torch.from_numpy(teacher["ball_weight"]) > 0,
                    camera[:, 3:6],
                )
            )
        views.setdefault(row["clip"], {})[row["camera"]] = values
    clips = {
        k: np.mean([v[c] for c in CAMERAS], axis=0).tolist() for k, v in views.items()
    }
    ball, depth, reverse, reverse_depth = np.mean(list(clips.values()), axis=0).tolist()
    if not np.isfinite([ball, depth, reverse, reverse_depth]).all() or reverse <= 0:
        raise ValueError("Invalid control or nonfinite metrics")
    return dict(
        split="train",
        **({"ball_ray": True} if ball_ray else {}),
        checkpoint=file_sha256(checkpoint),
        dataset=saved["digest"],
        source=SOURCE,
        seed=0,
        columns=["ball_m", "depth_m", "reverse_ball_m", "reverse_depth_m"],
        views=views,
        clips=clips,
        ball_m=ball,
        depth_m=depth,
        reverse_ball_m=reverse,
        reverse_depth_m=reverse_depth,
        improvement=1 - ball / reverse,
        proceed=decision(ball, depth, reverse),
    )

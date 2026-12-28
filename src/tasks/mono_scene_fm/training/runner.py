"""Fixed-budget one-example updates. A restart writes to a fresh run."""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections.abc import Iterable, Iterator, Sequence
from copy import deepcopy
from pathlib import Path

import torch
from torch import Tensor

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.artifact_store import ArtifactStore
from src.utils.io import save_json, save_json_atomic

from ..configuration.flow import FlowConfig
from ..features.inputs import Row
from ..inference.euler import generate
from ..models.state import Scene, Statistics
from ..models.transformer import Velocity
from .data import Dataset, Example, statistics
from .disk import Staging, reading
from .ending import Outlook
from .objective import flow_loss
from .occlusion import detection_counts, draw_hidden
from .prefetch import pinned_prefetch, prefetch
from .saving import send, send_or_warn
from .synthetic import BallExample, ball_loss
from .web_2d import MixedDataset, WebExample, draw_at, validate_web_config, web_loss

SEED = 42
LAST = Path("logs/version_0/checkpoints/last.ckpt")
RECOVERY = (LAST.with_name("resume-0.ckpt"), LAST.with_name("resume-1.ckpt"))
MANIFEST = "checkpoint.json"


def lr_factor(cfg: FlowConfig, completed: int) -> float:
    """LambdaLR prepares the *next* update, including update 1 at construction."""
    step = completed + 1
    if step <= cfg.warmup_updates:
        return float(step / cfg.warmup_updates)
    if cfg.schedule == "constant":
        return 1.0
    if step >= cfg.updates:
        return 0.0
    peak = max(1, cfg.warmup_updates)
    progress = (step - peak) / (cfg.updates - peak)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def network(cfg: FlowConfig, device: torch.device) -> Velocity:
    root = (
        Path("/hpc_share") / os.environ["USER"] if device.type == "cuda" else Path(".")
    )
    return Velocity(cfg, root / "ckpt")


def same_statistics(a: Statistics, b: Statistics) -> bool:
    """Bitwise, on the CPU."""

    def values(stats: Statistics) -> list[Tensor]:
        rms = () if stats.temporal_rms is None else (stats.temporal_rms,)
        return [x.cpu() for x in (*stats.mean, *stats.std, *rms)]

    x, y = values(a), values(b)
    return len(x) == len(y) and all(map(torch.equal, x, y))


def restore(
    path: Path,
    cfg: FlowConfig,
    data: Dataset,
    commit: str,
    device: torch.device,
    *,
    final: bool = True,
) -> tuple[Velocity, Statistics, Row]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (
        FlowConfig.model_validate(saved["config"]) != cfg
        or saved["dataset"] != data.identity
        or (not final and saved["commit"] != commit)
        or saved["seed"] != cfg.seed
        or saved["torch"] != str(torch.__version__)
        or saved["device"] != device.type
        or saved["generation_weights"] != cfg.generation_weights
        or ("ema" in saved) != (cfg.ema_decay is not None)
        or not 0 < saved["step"] <= cfg.updates
        or final
        and saved["step"] != cfg.updates
    ):
        raise ValueError("Incompatible checkpoint provenance, settings or step")
    model = network(cfg, device)
    # The optimizer always resumes from the live parameters.
    model.weight_source = cfg.generation_weights if final else "model"
    model.load_state_dict(saved[model.weight_source], strict=True)
    rms = saved.get("temporal_rms")
    if cfg.temporal_weight and (
        not isinstance(rms, Tensor)
        or rms.shape != (2, 3)
        or not torch.isfinite(rms).all()
        or not (rms > 0).all()
    ):
        raise ValueError("Missing or invalid train temporal RMS")
    stats = Statistics(Scene(*saved["mean"]), Scene(*saved["std"]), rms)
    if data.stats is not None and not same_statistics(stats, data.stats):
        raise ValueError("The checkpoint and the dataset have different statistics")
    return model.to(device).eval(), stats.to(device), saved


def numbers(terms: dict[str, Tensor]) -> dict[str, float]:
    values = torch.stack(list(terms.values())).detach().cpu()
    if not values.isfinite().all():
        raise FloatingPointError("Non-finite flow loss")
    return dict(zip(terms, values.tolist(), strict=True))


def weights_finite(model: Velocity) -> bool:
    return all(bool(p.isfinite().all()) for p in model.parameters())


def monitor(
    model: Velocity, stats: Statistics, examples: list[Example], device: torch.device
) -> dict[str, float]:
    model.eval()
    rng = torch.Generator(device=device).manual_seed(model.cfg.seed)
    with torch.no_grad():
        losses = [
            flow_loss(model, e.loaded(), stats, rng, monitor=True) for e in examples
        ]
    return numbers(
        {key: torch.stack([item[key] for item in losses]).mean() for key in losses[0]}
    )


def order_at(step: int, size: int, seed: int = SEED) -> int:
    epoch, pos = divmod(step, size)
    g = torch.Generator().manual_seed(seed + epoch)
    return int(torch.randperm(size, generator=g)[pos])


def optimizer_for(model: Velocity) -> torch.optim.AdamW:
    cfg = model.cfg
    if not cfg.exclude_from_decay:
        return torch.optim.AdamW(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
    decay: list[Tensor] = []
    excluded: list[Tensor] = []
    for name, parameter in model.named_parameters():
        # Only the linear matrices decay. LayerNorm parameters, biases and
        # the learned object embedding are exempt.
        group = excluded if parameter.ndim < 2 or name == "object_id" else decay
        group.append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": excluded, "weight_decay": 0.0},
        ],
        lr=cfg.learning_rate,
    )


class Updater:
    """One synchronized optimizer update, shared by training and S3 timing."""

    def __init__(
        self,
        model: Velocity,
        stats: Statistics,
        rng: torch.Generator,
        *,
        mixed: bool = False,
    ):
        self.mixed = mixed
        self.model = model
        self.stats = stats
        self.rng = rng
        cfg = model.cfg
        self.optimizer = optimizer_for(model)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda completed: lr_factor(cfg, completed)
        )
        self.ema: Velocity | None = None
        if cfg.ema_decay is not None:
            self.ema = deepcopy(model).eval().requires_grad_(False)
            self.ema.weight_source = "ema"
        self.previous: str | None = None  # example of the last completed update

    def step(
        self, sample: Example | WebExample | BallExample, *, overlap: bool = False
    ) -> Row:
        model, optimizer, ema = self.model, self.optimizer, self.ema
        cfg, device = model.cfg, self.rng.device
        if device.type == "cuda":
            if not overlap:
                torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        tic = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        # CPU coin keyed by update for exact resume, independent of GPU noise.
        feedback = (
            cfg.feedback_limit is not None
            and random.Random((cfg.seed << 32) + self.scheduler.last_epoch).random()
            < 0.5
        )
        # Separate from both the feedback coin and the FM noise stream.
        hide_video = cfg.video_dropout > 0 and (
            random.Random(f"video:{cfg.seed}:{self.scheduler.last_epoch}").random()
            < cfg.video_dropout
        )
        hidden = None
        if cfg.detection_dropout:
            if (
                isinstance(sample, BallExample)
                or sample.pose is None
                or sample.ball_2d is None
            ):
                raise ValueError("Detection dropout is for complete scenes")
            hidden = draw_hidden(
                cfg.detection_dropout,
                sample.frames,
                sample.player_slots or (True,) * 4,
                random.Random(f"detections:{cfg.seed}:{self.scheduler.last_epoch}"),
            )
            counts = detection_counts(sample.pose, sample.ball_2d, hidden)
        time_rng = None
        if cfg.tau == "zero_logit_mix":
            time_rng = random.Random(f"fm-time:{cfg.seed}:{self.scheduler.last_epoch}")
        if isinstance(sample, BallExample):
            hide_video = True
            terms = ball_loss(model, sample, self.stats, self.rng, feedback=feedback)
        elif isinstance(sample, WebExample):
            feedback = False
            terms = web_loss(model, sample, self.stats, self.rng, hidden=hidden)
        else:
            terms = flow_loss(
                model,
                sample,
                self.stats,
                self.rng,
                feedback=feedback,
                hide_video=hide_video,
                hidden=hidden,
                time_rng=time_rng,
            )
        terms["total"].backward()
        try:
            loss = numbers(terms)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
        except (FloatingPointError, RuntimeError) as exc:
            exc.add_note(f"Update {self.scheduler.last_epoch + 1}: {sample.name}")
            if not weights_finite(model):
                exc.add_note(f"Weights already non-finite after {self.previous}")
            raise
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        self.scheduler.step()
        if ema is not None:
            assert cfg.ema_decay is not None
            with torch.no_grad():
                for avg, live in zip(ema.parameters(), model.parameters(), strict=True):
                    avg.lerp_(live, 1 - cfg.ema_decay)
        if device.type == "cuda":
            if overlap:
                # Release the current slot without blocking the next H2D copy.
                torch.cuda.current_stream(device).synchronize()
            else:
                torch.cuda.synchronize(device)
        row: Row = dict(
            step=self.scheduler.last_epoch,
            name=sample.name,
            frames=sample.frames,
            learning_rate=lr,
            grad_norm_before_clip=float(grad_norm),
            seconds=time.monotonic() - tic,
            train=loss,
        )
        if isinstance(sample, BallExample):
            row["example_kind"] = "synthetic_ball"
        elif isinstance(sample, WebExample):
            row["example_kind"] = "web_2d"
        elif self.mixed:
            meiji = sample.row.get("recording") is not None
            row["example_kind"] = "meiji_3d" if meiji else "3d"
        if cfg.feedback_limit is not None:
            row["feedback"] = feedback
        if cfg.video_dropout:
            row["video_dropped"] = hide_video
        if hidden is not None:
            row["hidden_times"] = dict(
                players=hidden.players.sum(0).tolist(), ball=int(hidden.ball.sum())
            )
            row.update(counts)
        if device.type == "cuda":
            row.update(
                peak_allocated=torch.cuda.max_memory_allocated(device),
                peak_reserved=torch.cuda.max_memory_reserved(device),
            )
        self.previous = sample.name
        return row


def mixed_index(step: int, supervised: int, web: int, seed: int) -> int:
    """Index into the two concatenated pools, preserving 3D presentation order."""
    kind, ordinal = draw_at(seed, step)
    if kind == "3d":
        return order_at(ordinal, supervised, seed)
    return supervised + order_at(ordinal, web, seed)


def shared_at(seed: int, step: int, mix: tuple[int, int]) -> tuple[bool, int]:
    """Whether a three-camera example is due, and the ordinal within its own kind."""
    base, extra = mix
    block, pos = divmod(step, base + extra)
    rng = random.Random(f"meiji-3d:{seed}:{block}")
    due = sorted(rng.sample(range(base + extra), extra))
    before = sum(p < pos for p in due)
    if pos in due:
        return True, block * extra + before
    return False, block * base + pos - before


def example_index(
    step: int, sizes: tuple[int, int, int], mix: tuple[int, int] | None, seed: int
) -> int:
    """Index into the match, Web and three-camera pools, one after the other.

    Without the three-camera examples, the sequence is that of the existing runs.
    With them, the other updates still follow it, only later.
    """
    match, web, meiji = sizes
    if (mix is None) != (meiji == 0):
        raise ValueError("Three-camera examples and their share disagree")
    if mix is not None:
        due, step = shared_at(seed, step, mix)
        if due:
            return match + web + order_at(step, meiji, seed)
    if web:
        return mixed_index(step, match, web, seed)
    return order_at(step, match, seed)


def updates(
    updater: Updater,
    examples: Sequence[Example | WebExample],
    order: Iterable[int],
    *,
    resident: bool = False,
    pinned: bool = False,
    staging: Staging | None = None,
) -> Iterator[Row]:
    if pinned:
        for sample, waited, copied, size, disk in pinned_prefetch(
            examples, order, updater.rng.device, staging
        ):
            row = updater.step(sample, overlap=True)
            row.update(
                feature_bytes=size,
                transfer_seconds=copied,
                transfer_gb_per_s=size / (1e9 * copied) if copied else None,
                prefetch_wait_seconds=waited,
                seconds=row["seconds"] + waited,
                **disk,
            )
            yield row
        return
    if resident or not updater.model.cfg.features:
        for index in order:
            row = updater.step(examples[index])
            if resident:
                row.update(feature_bytes=0, prefetch_wait_seconds=0.0)
            yield row
        return
    for sample, waited, size in prefetch(
        examples, order, pin=updater.rng.device.type == "cuda"
    ):
        # step synchronizes CUDA, so the consumed host slot can now be reused.
        row = updater.step(sample)
        row.update(
            feature_bytes=size,
            prefetch_wait_seconds=waited,
            seconds=row["seconds"] + waited,
        )
        yield row


def train(
    cfg: FlowConfig,
    data: Dataset,
    store: ArtifactStore,
    commit: str,
    device: torch.device,
    resume: Path | None = None,
) -> Row:
    smoke = cfg.purpose == "smoke"
    if (
        data.identity.get("probe")
        or smoke != data.identity["smoke"]
        or (not smoke and not data.val)
    ):
        raise ValueError("Configuration and split disagree")
    if cfg.teacher_version is not None and data.stats is None:
        raise ValueError("The runs on a common teacher share one set of statistics")
    if isinstance(data, MixedDataset):
        validate_web_config(cfg)
    samples = data.update_examples(cfg)
    if {e.name for e in data.meiji_train} & {e.name for e in [*samples, *data.val]}:
        raise ValueError("Three-camera examples must be distinct from the match")
    root = store.local_root
    (root / LAST.parent).mkdir(parents=True, exist_ok=False)
    torch.manual_seed(cfg.seed)
    rng = torch.Generator(device=device).manual_seed(cfg.seed)
    start = 0
    probe = None
    if resume is None:
        stats = data.stats
        if stats is None:
            stats = statistics(data.train, temporal=bool(cfg.temporal_weight))
        stats = stats.to(device)
        model = network(cfg, device).to(device)
        if smoke:
            probe = monitor(model, stats, data.train, device)
    else:
        model, stats, saved = restore(resume, cfg, data, commit, device, final=False)
        start = saved["step"]
        if start == cfg.updates:
            raise ValueError("Training already finished")
        rng.set_state(saved["rng"])
        probe = saved["initial_probe"]
    web = data.web_train if isinstance(data, MixedDataset) else ()
    updater = Updater(model, stats, rng, mixed=bool(web or data.meiji_train))
    optimizer, scheduler, ema = updater.optimizer, updater.scheduler, updater.ema
    if resume is not None:
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        if (
            scheduler.last_epoch != start
            or scheduler.get_last_lr()
            != [cfg.learning_rate * lr_factor(cfg, start)] * len(optimizer.param_groups)
            or scheduler.get_last_lr() != [g["lr"] for g in optimizer.param_groups]
        ):
            raise ValueError("Scheduler and optimizer disagree with the saved step")
        if ema is not None:
            ema.load_state_dict(saved["ema"], strict=True)
        if cfg.dropout:
            if device.type == "cuda":
                torch.cuda.set_rng_state(saved["dropout_rng"], device)
            else:
                torch.set_rng_state(saved["dropout_rng"])
        del saved
    provenance = dict(
        config=cfg.model_dump(),
        commit=commit,
        seed=cfg.seed,
        dataset=data.identity,
        device=device.type,
        torch=str(torch.__version__),
        initial_probe=probe,
        generation_weights=cfg.generation_weights,
    )
    progress = None if data.staging is None else data.staging.disk.progress
    begun = save_json(dict(**provenance, start=start), root / "config.json")
    send(store, [begun], progress)
    log = root / "logs/version_0/metrics.jsonl"
    pool = [*samples, *web, *data.meiji_train]
    sizes = len(samples), len(web), len(data.meiji_train)
    order = (
        example_index(i, sizes, cfg.meiji_mix, cfg.seed)
        for i in range(start, cfg.updates)
    )
    io_wait = 0.0
    byte_count = 0
    transfer_time = 0.0
    from_disk: list[Row] = []
    unsent: list[Row] = []
    outlook = None if data.ends is None else Outlook(start, cfg.updates, data.ends)
    for row in updates(
        updater,
        pool,
        order,
        resident=data.resident,
        pinned=data.pinned,
        staging=data.staging,
    ):
        if "disk_bytes" in row:
            from_disk.append({k: v for k, v in row.items() if k.startswith("disk_")})
        transfer_time += row.get("transfer_seconds", 0.0)
        io_wait += row.get("prefetch_wait_seconds", 0.0)
        byte_count += row.get("feature_bytes", 0)
        step = row["step"]
        last = step == cfg.updates
        validate = step % cfg.validate_every == 0 or last
        save_checkpoint = step % cfg.checkpoint_every == 0 or last
        if validate:
            if smoke:
                row["probe"] = monitor(model, stats, data.train, device)
            else:
                row["val"] = monitor(model, stats, data.val, device)
        if unsent and unsent[-1]["step"] == step - 1:
            row["checkpoint_not_sent"] = unsent[-1]
        if outlook is not None and (expected := outlook.after(step)):
            row["outlook"] = expected
        line = json.dumps(row, allow_nan=False)
        with log.open("a") as f:
            print(line, file=f)
        if smoke or step <= 10 or validate or save_checkpoint:
            print(line, flush=True)
        if save_checkpoint:
            # S4 compares against what the in-memory S3 model actually produced.
            reference = {}
            if last and smoke:
                generator = model.eval() if ema is None else ema
                reference = {
                    e.name: tuple(
                        generate(
                            generator,
                            stats,
                            e.features,
                            e.frames,
                            pose=e.pose,
                            ball_2d=e.ball_2d,
                        )
                    )
                    for e in data.train
                }
            # Never overwrite the file that the manifest names. Only the final step
            # produces LAST.
            checkpoint = root / (
                LAST if last else RECOVERY[(step // cfg.checkpoint_every) % 2]
            )
            pending = checkpoint.with_suffix(".tmp")
            torch.save(
                dict(
                    **provenance,
                    step=step,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    **({"ema": ema.state_dict()} if ema is not None else {}),
                    rng=rng.get_state(),
                    dropout_rng=(
                        torch.cuda.get_rng_state(device)
                        if device.type == "cuda"
                        else torch.get_rng_state()
                    )
                    if cfg.dropout
                    else None,
                    mean=tuple(stats.mean),
                    std=tuple(stats.std),
                    temporal_rms=stats.temporal_rms,
                    reference=reference,
                ),
                pending,
            )
            pending.replace(checkpoint)
            # From here on a restart on the server finds this checkpoint, sent or not.
            manifest = save_json_atomic(
                dict(step=step, file=checkpoint.name, sha256=file_sha256(checkpoint)),
                root / MANIFEST,
            )
            files = (log, checkpoint, manifest)
            if last:
                send(store, files, progress)
            elif failure := send_or_warn(store, files, step, progress):
                unsent.append(failure)
    if smoke and (probe is None or row["probe"]["total"] >= probe["total"]):
        raise RuntimeError("S3 fixed-noise two-example loss did not decrease")
    return dict(
        initial_probe=probe,
        final=row,
        checkpoints_not_sent=unsent,
        **(
            {"feature_bytes": byte_count, "prefetch_wait_seconds": io_wait}
            if cfg.features
            else {}
        ),
        **(
            dict(
                transfer_seconds=transfer_time,
                transfer_gb_per_s=byte_count / (1e9 * transfer_time)
                if transfer_time
                else None,
            )
            if data.pinned
            else {}
        ),
        **(
            dict(disk=reading(from_disk), all_reads=data.staging.disk.totals())
            if data.staging is not None
            else {}
        ),
        parameters=sum(p.numel() for p in model.parameters()),
        checkpoint_sha256=file_sha256(root / LAST),
    )


def reproduce(
    model: Velocity, stats: Statistics, examples: list[Example], saved: Row
) -> Row:
    if model.cfg.purpose != "smoke" or saved["step"] != model.cfg.updates:
        raise ValueError("S4 requires a final smoke checkpoint")
    differences: Row = {}
    for sample in examples:
        result = generate(
            model,
            stats,
            sample.features,
            sample.frames,
            pose=sample.pose,
            ball_2d=sample.ball_2d,
        )
        errors = {}
        for name, x, y in zip(
            Scene._fields, result, saved["reference"][sample.name], strict=True
        ):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
            errors[name] = float((x - y).abs().max())
        differences[sample.name] = errors
    return differences

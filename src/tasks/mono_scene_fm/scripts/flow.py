"""Single-stage A100 entry point. Run via scripts/meiji/submit_fm.sh."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
)
from src.utils.artifact_store import RcloneArtifactStore
from src.utils.io import save_json

from ..allmatch.data import NAME as ALLMATCH
from ..allmatch.data import (
    AllMatch,
    AllMatchFeatures,
    earlier_versions,
    load_scored,
)
from ..allmatch.job import tell_stuck
from ..allmatch.score import evaluate_allmatch
from ..ball.store import AI_VERSION
from ..configuration.experiments import CONFIGS, experiments
from ..configuration.flow import FlowConfig
from ..evaluation.body import Body
from ..evaluation.diagnostics import evaluate_development
from ..evaluation.probe import probe
from ..evaluation.report import evaluate
from ..evaluation.web import evaluate_web
from ..features.inputs import Row, VideoInputs
from ..features.paths import shared_feature_directory
from ..inference.euler import generate
from ..models.feedback import clipped_ray_centres, clipped_ray_points
from ..multiview.data import load_meiji, mix_meiji
from ..multiview.score import evaluate_meiji
from ..training.data import Dataset, Example, load_dataset
from ..training.disk import MB_PER_S, SharedDisk
from ..training.ending import Progress, guard
from ..training.placement import PreparedData
from ..training.runner import reproduce, restore, train
from ..training.saving import ATTEMPT_SECONDS, LAST, MANIFEST, RECOVERY
from ..training.timing import time_updates, timing_config
from ..training.web_2d import MixedDataset, WebExample
from ..visualization.replay import replay
from ..web.data import load_web


def store(
    directory: Path,
    remote_root: str,
    kind: type[RcloneArtifactStore] = RcloneArtifactStore,
) -> RcloneArtifactStore:
    return kind(
        directory,
        remote="gdrive",
        remote_root=remote_root,
        config_path=Path(os.environ["RCLONE_CONFIG"]),
    )


def run_directory() -> Path:
    """For files that are too large for ``/tmp`` and not among the results."""
    return Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"]).parent


def named_checkpoint(root: Path) -> FileRef:
    """The file that the manifest in the directory of a run names."""
    doc = json_object((root / MANIFEST).read_bytes(), "checkpoint")
    if doc["file"] not in {path.name for path in (LAST, *RECOVERY)}:
        raise ValueError("Unknown checkpoint file")
    return FileRef(root / LAST.parent / doc["file"], doc["sha256"])


def fetch(
    directory: Path,
    run: str,
    smoke: bool,
    name: str | None = None,
    progress: Progress | None = None,
) -> Path:
    """The latest checkpoint of a run, or the last one after its end.

    A run of this work root still has its files, among them what Drive never received.
    Only a run that is not here comes from Drive, into ``directory``.
    """
    if name is not None and (smoke or name not in experiments()):
        raise ValueError("Invalid grouped checkpoint")
    group = "fm-s3" if smoke else "fm-train" if name is None else "fm-train-group"
    return fetch_from(directory, run, group, name, progress)


def fetch_from(
    directory: Path,
    run: str,
    group: str,
    name: str | None = None,
    progress: Progress | None = None,
) -> Path:
    """``group`` is the directory of the output of such runs.

    ``progress`` belongs to the job that ``guard`` watches, if any: Drive may take longer
    than the disk may stay quiet.
    """
    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}", run):
        raise ValueError("Invalid training run ID")
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])  # runs/<run ID>/<files>
    here = output.parents[1] / run / output.name / (name or "")
    if (here / MANIFEST).is_file():
        found: Path = named_checkpoint(here).verify()
        return found
    # Keep the Drive mount prefix supplied by meiji-ia for this attempt.
    current = PurePosixPath(os.environ["TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT"])
    task = current.parents[2]
    if task.parts[-2:] != ("outputs", "mono_scene_fm"):
        raise ValueError("Unexpected Drive outputs path")
    archive = store(directory, str(task / "train" / group / run / (name or "")))

    def receive(path: Path) -> None:
        with progress.without_reads(ATTEMPT_SECONDS) if progress else nullcontext():
            archive.fetch_file(path)

    receive(directory / MANIFEST)
    sent = named_checkpoint(directory)
    receive(sent.path)
    checkpoint: Path = sent.verify()
    return checkpoint


def gpu_device() -> torch.device:
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_properties(device)
    if (
        os.environ["LSB_QUEUE"] != "gpu"
        or torch.cuda.device_count() != 1
        or "A100" not in gpu.name
        or gpu.total_memory < 78 * 2**30
    ):
        raise RuntimeError("Expected a single A100 80GB on the gpu queue")
    return device


def ray_limits(cfg: FlowConfig, data: Dataset) -> Row:
    """Check every ray input of the run: train, val and the clips mixed in."""
    examples: list[Example | WebExample] = [*data.train, *data.val, *data.meiji_train]
    if isinstance(data, MixedDataset):
        examples.extend(data.web_train)
    views = {}
    for example in examples:
        if example.pose is None or example.ball_2d is None:
            raise ValueError("Ball rays require calibrated detections")
        views[example.name] = (example.pose.camera, example.ball_2d)
    if cfg.ball_ray_origin == "closest":
        return dict(ball_ray_points=clipped_ray_points(views))
    cameras = {name: camera for name, (camera, _) in views.items()}
    return dict(ball_ray_centres=clipped_ray_centres(cameras))


def main(argv: list[str] | None = None, prepared: PreparedData | None = None) -> None:
    with ExitStack() as resources:
        _run(argv, prepared, resources)


def _run(
    argv: list[str] | None, prepared: PreparedData | None, resources: ExitStack
) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("s3", "s3time", "s4", "train", "evaluate", "visualize", "probe"),
    )
    parser.add_argument("features")
    parser.add_argument("teacher")
    parser.add_argument("config")
    parser.add_argument("run", nargs="?")
    parser.add_argument("names", nargs="*")
    parser.add_argument(
        "--web-val", action="store_true", help="Also score E026 Web val"
    )
    parser.add_argument(
        "--meiji-val", action="store_true", help="Also score the E028 recordings"
    )
    parser.add_argument(
        "--read-limit",
        type=float,
        default=MB_PER_S,
        help="evaluate on all matches: MB/s from the shared disk",
    )
    args = parser.parse_args(argv)
    stage = args.stage
    smoke = stage in ("s3", "s4")
    timing = stage == "s3time"
    if timing and args.run is not None:
        parser.error("s3time takes no run ID or example names")
    grouped = args.features == "configured"
    if args.web_val and (stage != "evaluate" or not grouped):
        parser.error("--web-val requires evaluate configured")
    if args.meiji_val and (stage != "evaluate" or not grouped):
        parser.error("--meiji-val requires evaluate configured")
    if stage == "probe" and (
        not grouped
        or args.config
        not in {"e003c", "e005-dinov3-fm", "e005-vjepa-fm", "e005-da3-fm"}
        or args.run
    ):
        parser.error("Use probe configured TEACHER followed by one encoder experiment")
    if grouped:
        if smoke or timing:
            parser.error("Use a production stage for experiments")
        cfg = experiments()[args.config]
        directories = tuple(shared_feature_directory(f.version) for f in cfg.features)
    else:
        raw = (CONFIGS / f"{args.config}.json").read_bytes()
        cfg = timing_config(raw) if timing else FlowConfig.model_validate_json(raw)
        directories = (shared_feature_directory(args.features),)
    if smoke != (cfg.purpose == "smoke"):
        raise ValueError("Incompatible config purpose")
    device = gpu_device()
    gpu = torch.cuda.get_device_properties(device)
    root = Path("/hpc_share") / os.environ["USER"]
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])
    if grouped:
        output = output / args.config
        output.mkdir()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    start = time.monotonic()
    source = None
    placement: Row = {}
    allmatch = None
    progress: Progress | None = None  # of a job that ``guard`` watches
    scored: dict[str, Dataset] = {}
    if prepared is None and (
        cfg.allmatch_version is not None or args.teacher == ALLMATCH
    ):
        if stage != "evaluate" or args.teacher != ALLMATCH:
            raise ValueError(
                f"Runs on all matches: train-group, or evaluate {ALLMATCH}"
            )
        if cfg.allmatch_version is None:
            raise ValueError(f"{ALLMATCH} is for the run on all matches")
        if args.web_val or args.meiji_val:
            raise ValueError(
                "The model trained on two of the recordings of --meiji-val"
            )
        disk = SharedDisk(args.read_limit)
        progress = disk.progress
        resources.enter_context(guard(disk.progress, tell_stuck(disk)))
        # The training grids are not read again. Their manifests are in the identity.
        allmatch = AllMatch(root / "data/mono_scene_fm" / args.teacher)
        allmatch.require_all()
        grids = AllMatchFeatures(
            allmatch.source, earlier_versions(root / "data"), cfg.features[0]
        )
        scored = {
            name: load_scored(allmatch, grids, name, disk).open()
            for name in allmatch.scored_rows()
        }
        dataset = next(iter(scored.values()))
    elif prepared is None:
        source = VideoInputs(root / "data/4891-match001-v1")
        dataset = load_dataset(
            source,
            directories,
            root / "data/mono_scene_fm" / args.teacher / "teacher",
            smoke=smoke or timing,
            specs=cfg.features,
            skeleton=cfg.skeleton,
            ball_2d=cfg.ball_2d,
            ball_version=cfg.ball_version,
            teacher_version=cfg.teacher_version,
            probe=stage == "probe",
        )
        if cfg.web_version is not None:
            # The checkpoint is bound to the exact mixture, not only to the match.
            dataset = load_web(cfg, "train").mix(dataset)
        if cfg.meiji_version is not None:
            dataset = mix_meiji(dataset, load_meiji(cfg))
    else:
        if not grouped or stage != "train":
            raise ValueError("Only train-group can supply prepared features")
        dataset, placement = resources.enter_context(prepared.worker(device))
        if dataset.staging is not None:
            progress = dataset.staging.disk.progress
    cfg = dataset.bind(cfg)
    info: Row = dict(
        stage=stage,
        commit=commit,
        config=cfg.model_dump(exclude={"updates"} if timing else None),
        dataset=dataset.identity,
        job=os.environ["LSB_JOBID"],
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=gpu.name,
        data_seconds=time.monotonic() - start,
        source_run=args.run,
    )
    info.update(placement)
    if cfg.ball_ray:
        info.update(ray_limits(cfg, dataset))
    if grouped:
        info["experiment"] = args.config
        if cfg.ball_version == AI_VERSION:
            info["reference_only"] = True
    if not timing:
        print(json.dumps(info), flush=True)
    with (
        TemporaryDirectory(dir=run_directory()) as temp,
        sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]),
    ):
        checkpoint = None
        if args.run:
            checkpoint = fetch(
                Path(temp),
                args.run,
                smoke,
                args.config if grouped else None,
                progress,
            )
            info["source_sha256"] = file_sha256(checkpoint)
            on_drive = checkpoint.is_relative_to(temp)
            info["source_from"] = "Drive" if on_drive else "server"
            print(f"Checkpoint from {info['source_from']}: {checkpoint}", flush=True)
        if timing:
            assert source is not None
            info["result"] = time_updates(cfg, dataset, source, device)
        elif stage == "probe":
            info["result"] = dict(
                development_only=True,
                scores={cfg.features[0].version: probe(dataset, device)},
            )
        elif stage in ("train", "s3"):
            remote = PurePosixPath(os.environ["TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT"])
            archive = store(output, str(remote / args.config if grouped else remote))
            info["generation_weights"] = cfg.generation_weights
            info["result"] = train(cfg, dataset, archive, commit, device, checkpoint)
        else:
            if checkpoint is None:
                raise ValueError("A training run is required")
            model, stats, saved = restore(checkpoint, cfg, dataset, commit, device)
            info["training_commit"] = saved["commit"]
            info["generation_weights"] = model.weight_source
            if stage == "s4":
                info["max_abs"] = reproduce(model, stats, dataset.train, saved)
            else:
                body, info["body_sha256"] = Body.load(root / "ckpt", device)
                if allmatch is not None:
                    info["result"] = evaluate_allmatch(
                        model,
                        stats,
                        allmatch,
                        {name: part.val for name, part in scored.items()},
                        body,
                        output,
                    )
                elif stage == "evaluate":
                    info["result"] = (
                        evaluate_development(model, stats, dataset, body, output)
                        if grouped
                        else evaluate(model, stats, dataset.val, body, output)
                    )
                    if args.web_val:
                        info["web_val"] = evaluate_web(
                            model, stats, load_web(cfg, "val"), output
                        )
                    if args.meiji_val:
                        info["meiji_val"] = evaluate_meiji(
                            model,
                            stats,
                            root / "data/mono_scene_fm/meiji3",
                            body,
                            output / "meiji3",
                        )
                else:
                    assert source is not None
                    val = {e.name: e for e in dataset.val}
                    if not args.names or not set(args.names) <= val.keys():
                        raise ValueError("Select val examples from ranking.json")
                    info["names"] = args.names
                    for name in args.names:
                        e = val[name]
                        prediction = generate(
                            model,
                            stats,
                            e.features,
                            e.frames,
                            pose=e.pose,
                            ball_2d=e.ball_2d,
                        )
                        replay(
                            e,
                            source.decode(e.row, e.table),
                            body(e.target()),
                            body(prediction),
                            output / name,
                        )
    info["seconds"] = time.monotonic() - start
    summary = save_json(info, output / "summary.json")
    print(summary if timing else json.dumps(info), flush=True)


if __name__ == "__main__":
    main()

"""Single-stage A100 entry point. Run via scripts/meiji/submit_fm.sh."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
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

from ..configuration.flow import FlowConfig
from ..evaluation.body import Body
from ..evaluation.report import evaluate
from ..features.inputs import Row, VideoInputs
from ..features.paths import feature_directory
from ..inference.euler import generate
from ..training.data import load_dataset
from ..training.runner import LAST, RECOVERY, reproduce, restore, train
from ..training.timing import time_updates, timing_config
from ..visualization.replay import replay


def store(directory: Path, remote_root: str) -> RcloneArtifactStore:
    return RcloneArtifactStore(
        directory,
        remote="gdrive",
        remote_root=remote_root,
        config_path=Path(os.environ["RCLONE_CONFIG"]),
    )


def fetch(directory: Path, run: str, smoke: bool) -> Path:
    experiment = "fm-s3" if smoke else "fm-train"
    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-[a-f0-9]{4}", run):
        raise ValueError("Invalid training run ID")
    # Keep the Drive mount prefix supplied by meiji-ia for this attempt.
    current = PurePosixPath(os.environ["TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT"])
    task = current.parents[2]
    if task.parts[-2:] != ("outputs", "mono_scene_fm"):
        raise ValueError("Unexpected Drive outputs path")
    archive = store(directory, str(task / "train" / experiment / run))
    manifest = directory / "checkpoint.json"
    archive.fetch_file(manifest)
    doc = json_object(manifest.read_bytes(), "checkpoint")
    if doc["file"] not in {path.name for path in (LAST, *RECOVERY)}:
        raise ValueError("Unknown checkpoint file")
    checkpoint: Path = directory / LAST.parent / doc["file"]
    archive.fetch_file(checkpoint)
    FileRef(checkpoint, doc["sha256"]).verify()
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("s3", "s3time", "s4", "train", "evaluate", "visualize")
    )
    parser.add_argument("features")
    parser.add_argument("teacher")
    parser.add_argument("config")
    parser.add_argument("run", nargs="?")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    stage = args.stage
    smoke = stage in ("s3", "s4")
    timing = stage == "s3time"
    if timing and args.run is not None:
        parser.error("s3time takes no run ID or example names")
    raw = (Path(__file__).parents[1] / "configs" / f"{args.config}.json").read_bytes()
    cfg = timing_config(raw) if timing else FlowConfig.model_validate_json(raw)
    if smoke != (cfg.purpose == "smoke") or os.environ["LSB_QUEUE"] != "gpu":
        raise ValueError("Incompatible config purpose or LSF queue")
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_properties(device)
    if (
        torch.cuda.device_count() != 1
        or "A100" not in gpu.name
        or gpu.total_memory < 78 * 2**30
    ):
        raise RuntimeError("Expected a single A100 80GB")
    root = Path("/hpc_share") / os.environ["USER"]
    output = Path(os.environ["TENNIS_MEIJI_IA_OUTPUT_DIR"])
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    start = time.monotonic()
    source = VideoInputs(root / "data/4891-match001-v1")
    dataset = load_dataset(
        source,
        feature_directory(args.features),
        root / "data/mono_scene_fm" / args.teacher / "teacher",
        smoke=smoke or timing,
    )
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
    if not timing:
        print(json.dumps(info), flush=True)
    with (
        TemporaryDirectory(dir=os.environ["TENNIS_MEIJI_IA_INPUT_DIR"]) as temp,
        sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]),
    ):
        checkpoint = None
        if args.run:
            checkpoint = fetch(Path(temp), args.run, smoke)
            info["source_sha256"] = file_sha256(checkpoint)
        if timing:
            info["result"] = time_updates(cfg, dataset, source, device)
        elif stage in ("train", "s3"):
            archive = store(output, os.environ["TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT"])
            info["generation_weights"] = cfg.generation_weights
            info["result"] = train(cfg, dataset, archive, commit, device, checkpoint)
        else:
            if checkpoint is None:
                raise ValueError("A training run is required")
            model, stats, saved = restore(checkpoint, cfg, dataset, commit, device)
            info["generation_weights"] = model.weight_source
            if stage == "s4":
                info["max_abs"] = reproduce(model, stats, dataset.train, saved)
            else:
                body, info["body_sha256"] = Body.load(root / "ckpt", device)
                if stage == "evaluate":
                    info["result"] = evaluate(model, stats, dataset.val, body, output)
                else:
                    val = {e.name: e for e in dataset.val}
                    if not args.names or not set(args.names) <= val.keys():
                        raise ValueError("Select val examples from ranking.json")
                    info["names"] = args.names
                    for name in args.names:
                        e = val[name]
                        prediction = generate(model, stats, e.features, e.frames)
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

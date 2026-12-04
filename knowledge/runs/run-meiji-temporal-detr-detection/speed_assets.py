"""Reuse the pinned single-frame adapters and the assets behind their speed receipts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib import import_module, metadata
from pathlib import Path
from typing import Any

import torch
from hydra import compose, initialize_config_dir
from protocol import (
    BASELINE_MODULE,
    BASELINE_RUN,
    EVALUATION_SHA256,
    SPEED_BASELINE_MODULE,
)

from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
from src.tennis_scene.evaluation.player_pose.bundle import pinned_file
from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark import Backend, BenchmarkAdapter
from src.utils.models.tensorrt_artifacts import EngineBundle

_DINO_RUN = Path("parent-2492-issue-2496-primary/person-model-speed-low-precision")
_RF_ROOT = Path("parent-2492-issue-2487-rfdetr/player-model-comparison")
_EC_ROOT = Path("parent-2492-issue-2487-edgecrafter/player-model-comparison/assets")
_RT_ROOT = Path("parent-2492-issue-2487-rtdetrv4/player-model-comparison/upstream")


def _verify(path: Path, pin: dict[str, Any]) -> Path:
    if (
        not path.is_file()
        or path.stat().st_size != pin["bytes"]
        or dual_sha256(path) != pin["sha256"]
    ):
        raise ValueError(f"Asset differs from published speed receipt: {path}")
    return path


def _dino(
    artifacts: Path, receipt: dict[str, Any], backend: Backend
) -> BenchmarkAdapter:
    module = import_module(f"{SPEED_BASELINE_MODULE}.speed_models")
    invocation = json.loads(
        (artifacts / _DINO_RUN / "invocation-detection.json").read_bytes()
    )["settings"]
    with initialize_config_dir(
        config_dir=str(Path("src/tennis_scene/configs").resolve()), version_base="1.3"
    ):
        raw = compose(
            config_name="pipeline",
            overrides=[
                f"paths.external_asset_root={invocation['external_assets']}",
                "device=cuda:0",
                "event_detection.method=rule",
            ],
        )
    config = PipelineRuntimeConfig.from_config(raw, bind_inputs=False).people
    weight = _verify(config.dino_checkpoint, receipt["weights"]["dino"])
    detector = config.runtime.dino_detector
    spec = receipt["case"]["settings"]
    if (
        detector.confidence != spec["dino_confidence"]
        or [detector.short_side, detector.max_long_side] != spec["dino_resize"]
    ):
        raise ValueError(
            "DINO pre-processing differs from the previous speed condition"
        )
    repo = config.dino_repository
    git = ["git", "-C", str(repo)]
    baseline_files = BASELINE_RUN.with_name("run-person-model-speed-baseline")
    source = json.loads((baseline_files / "inputs/manifest.json").read_bytes())[
        "detector"
    ]["external_source_sha"]
    if subprocess.check_output(
        [*git, "rev-parse", "HEAD"], text=True
    ).strip() != source or subprocess.check_output(
        [*git, "status", "--porcelain"], text=True
    ):
        raise ValueError(f"DINO checkout differs from the published source: {repo}")
    weights = {"dino": weight}
    engines = {}
    engine_dir = module.engine_paths(Path(invocation["trt_root"]))["dino"]
    if backend is Backend.PT16:
        ext = _verify(
            Path(invocation["dino_extension"]), receipt["weights"]["dino_msda_cuda"]
        )
        weights["dino_msda_cuda"] = ext
        os.environ["TENNIS_LAB_DINO_EXTENSION"] = str(ext)
    else:
        engines["dino"] = _verify(
            engine_dir / "engine.plan", receipt["engines"]["dino"]
        )
        EngineBundle.read(engine_dir)

    def load():
        with module.classify_startup(backend):
            return module.Dino(config, backend, engine_dir, 1)

    return BenchmarkAdapter(backend, load, weights, engines)


def _rf(artifacts: Path, receipt: dict[str, Any], backend: Backend) -> BenchmarkAdapter:
    module = import_module(f"{BASELINE_MODULE}.rfdetr")
    root = artifacts / _RF_ROOT
    sys.path.insert(0, str(root / "tooling/python"))
    if metadata.version("rfdetr") != module.CORE_VERSION:
        raise ValueError("RF-DETR Python overlay differs from the published version")
    weight = _verify(
        root / "tooling/rf-detr-large-2026.pth", receipt["weights"]["model"]
    )
    if receipt["weights"]["model"]["sha256"] != module.LARGE_SHA256:
        raise ValueError("RF-DETR speed receipt references a different checkpoint")
    engine = root / "rfdetr-l/trt16/batch-1/engine"
    if backend is Backend.TRT16:
        _verify(engine / "engine.plan", receipt["engines"]["plan"])
        EngineBundle.read(engine)
    return module.benchmark_adapter(
        module.Model(weight), backend, torch.device("cuda:0"), 1, engine
    )


def _ec(artifacts: Path, receipt: dict[str, Any], model_id: str) -> BenchmarkAdapter:
    sys.path.insert(0, str(BASELINE_RUN))  # The published module uses a sibling import.
    try:
        module = import_module(f"{BASELINE_MODULE}.edgecrafter")
    finally:
        sys.path.pop(0)
    root = artifacts / _EC_ROOT
    release = module.RELEASES[model_id]
    module.require_source(root / "EdgeCrafter")
    _verify(root / release.filename, receipt["weights"]["weights"])
    if receipt["weights"]["weights"]["sha256"] != release.sha256:
        raise ValueError("ECDet speed receipt references a different checkpoint")
    return module.make_benchmark_adapter(
        model_id, root, Backend.PT16, torch.device("cuda:0")
    )


def _rt(artifacts: Path, receipt: dict[str, Any], model_id: str) -> BenchmarkAdapter:
    module = import_module(f"{BASELINE_MODULE}.rtdetrv4")
    root = artifacts / _RT_ROOT
    sys.path.insert(0, str(root / "python-deps"))
    if (
        metadata.version("faster-coco-eval") != "1.8.1"
        or metadata.version("calflops") != "0.3.2"
    ):
        raise ValueError("RT-DETRv4 Python overlay differs from the published versions")
    weight_pin = receipt["weights"]["model"]
    weight = root / Path(weight_pin["path"]).name
    assets = module.Assets(model_id, root / "RT-DETRv4", weight)
    assets.verify()
    if (
        weight.stat().st_size != weight_pin["bytes"]
        or assets.weight_sha256 != weight_pin["sha256"]
    ):
        raise ValueError("RT-DETRv4 speed receipt references a different checkpoint")
    return module.benchmark_adapter(assets, Backend.PT16, torch.device("cuda:0"), None)


def open_adapter(
    artifacts: Path, model_id: str, backend: Backend
) -> tuple[BenchmarkAdapter, dict[str, Any]]:
    evidence = json.loads((BASELINE_RUN / "comparison-evidence.json").read_bytes())
    if evidence["evaluation"]["sha256"] != EVALUATION_SHA256:
        raise ValueError("Published speed records refer to a different cohort")
    (row,) = [
        row
        for row in evidence["conditions"]
        if (row["model_id"], row["backend"]) == (model_id, backend.value.lower())
    ]
    pin = row["timing"]
    report = json.loads(pinned_file(artifacts, pin).read_bytes())
    if (
        report["status"] not in {"ok", "parity_failed"}
        or report["case"]["batch_size"] != 1
        or report["case"]["backend"] != backend.value
    ):
        raise ValueError(
            "Expected the published batch-one report for the requested backend"
        )
    if model_id == "dino-swin-l":
        adapter = _dino(artifacts, report, backend)
    elif model_id == "rfdetr-l":
        adapter = _rf(artifacts, report, backend)
    elif model_id.startswith("ecdet-") and backend is Backend.PT16:
        adapter = _ec(artifacts, report, model_id)
    elif model_id.startswith("rtdetrv4-") and backend is Backend.PT16:
        adapter = _rt(artifacts, report, model_id)
    else:
        raise ValueError(f"No published adapter for {model_id}/{backend}")
    return adapter, {
        "prior_report": pin,
        "adapter_settings": report["case"]["settings"],
    }

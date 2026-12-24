import hashlib
import json
from dataclasses import asdict
from typing import Any, cast

import numpy as np
import pytest
import torch
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.tasks.ball_refiner_3d.configuration.data import CorruptionConfig
from src.tasks.ball_refiner_3d.configuration.generation import CameraSampling
from src.tasks.ball_refiner_3d.configuration.model import ModelConfig
from src.tasks.ball_refiner_3d.data.dataset import SharedDataset
from src.tasks.ball_refiner_3d.data.preprocessing import prepare
from src.tasks.ball_refiner_3d.data.schema import SCHEMA
from src.tasks.ball_refiner_3d.evaluation.evaluator import evaluate
from src.tasks.ball_refiner_3d.generate_dataset.cameras import sample_visible_cameras
from src.tasks.ball_refiner_3d.model_io.checkpoint import checkpoint_metadata
from src.tasks.ball_refiner_3d.model_io.factory import build_refiner
from src.tasks.ball_refiner_3d.physics.targets import FlightClock
from src.tasks.ball_refiner_3d.visualization.dataset_review.artifacts import (
    bundle_path,
    cache_root,
    sha256,
    write_bundle,
)
from src.tasks.ball_refiner_3d.visualization.dataset_review.contracts import (
    ReviewRequest,
    evaluation_profile,
)
from src.tasks.ball_refiner_3d.visualization.dataset_review.service import ReviewService
from src.utils.paths import PROJECT_ROOT
from tests.support.physics.ball_record import simulated_record


@pytest.fixture
def review(tmp_path):
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield _build_review(tmp_path)
    finally:
        torch.set_num_threads(previous)


def _build_review(tmp_path):
    data = tmp_path / "single_object"
    (data / "rallies").mkdir(parents=True)
    frames, records = 96, []
    time = np.arange(frames) / 60
    for index, split in enumerate(("train", "val", "test")):
        xyz = np.column_stack(
            (np.sin(time) + index * 0.3, -4 + 5 * time, 0.5 + np.sin(3 * time) ** 2)
        ).astype(np.float32)
        camera_config = CameraSampling(
            4, 1280, 720, 3, 12, 60, 120, 2, 12, 0.5, 2, 1024
        )
        cameras = sample_visible_cameras(
            camera_config, xyz, np.random.default_rng(index + 88)
        )
        assert cameras is not None
        _, record = simulated_record(
            frames,
            output_fps=60,
            sim_fps=240,
            hits=(15 * 4, 45 * 4, 85 * 4),
            hit_kinds=("shot", "bounce", "shot"),
        )
        path = data / "rallies" / f"rally_{index:06d}.npz"
        np.savez(
            path,
            xyz_m=xyz,
            uv_px=np.stack([c.project(xyz)[0] for c in cameras]).astype(np.float32),
            visible=np.ones((4, frames), dtype=bool),
            projection=np.stack([c.matrix for c in cameras]),
            time_s=time,
            camera_centers=np.stack([c.center for c in cameras]),
            intrinsic=np.stack([c.intrinsic for c in cameras]),
            rotation=np.stack([c.rotation for c in cameras]),
            **cast("dict[str, Any]", record.to_arrays()),
        )
        records.append(
            {
                "id": path.stem,
                "path": str(path.relative_to(data)),
                "frames": frames,
                "split": split,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    (data / "manifest.json").write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "image_size_wh": [1280, 720],
                "fps": 60,
                "views": 4,
                "records": records,
            }
        )
    )
    (data / "state.json").write_text(json.dumps({"status": "complete"}))
    dataset = SharedDataset(data)
    with initialize_config_dir(
        version_base=None,
        config_dir=str(PROJECT_ROOT / "src/tasks/ball_refiner_3d/configs"),
    ):
        raw: Any = OmegaConf.to_container(compose(config_name="train"), resolve=True)
    # Keep noisy review coverage as well as the new zero-noise training profile.
    raw["augmentation"].update(
        noise_p95_px=200.0,
        jitter_sigma_px=3.0,
        outlier_probability=0.1,
        isolated_probability=0.04,
    )
    corruption = CorruptionConfig(**raw["augmentation"])
    outputs = tmp_path / "outputs"
    for dim, architecture, physics in (
        (3, "regression", False),
        (3, "flow", False),
        (3, "regression", True),
    ):
        torch.manual_seed(len(architecture) + physics)
        model = build_refiner(
            ModelConfig(
                dim, architecture, 16, 1, 2, 0.0, 3, 64, 8, 10000.0, "swiglu", physics
            )
        ).eval()
        name = f"{dim}d-{architecture}" + ("-physics" if physics else "")
        run = outputs / name / "run"
        checkpoints = run / "logs/version_0/checkpoints"
        checkpoints.mkdir(parents=True)
        config = {
            **raw,
            "model": asdict(model.config),
            "training": {
                **raw["training"],
                "gan": {**raw["training"]["gan"], "enabled": False},
            },
        }
        (run / "config.yaml").write_text(yaml.safe_dump(config))
        payload = {
            **checkpoint_metadata(
                model, event_sigma_frames=2.0, clock=FlightClock(9.8, 1 / 240, 4)
            ),
            "model": model.state_dict(),
            "manifest_sha256": dataset.manifest_hash,
            "fps": 60,
            "step": 100,
            "validation_rmse": 0.25
            if physics
            else 0.2
            if architecture == "regression"
            else 0.3,
            "discriminator": None,
        }
        torch.save(payload, checkpoints / "best.ckpt")
        torch.save(
            {**payload, "validation_rmse": 0.4, "step": 200}, checkpoints / "last.ckpt"
        )
        report, predictions = evaluate(
            model,
            prepare(
                dataset.split("test"), dim, corruption, 20991, event_sigma_frames=2.0
            ),
            torch.device("cpu"),
            seed=20991,
            batch_size=32,
            physics=False,
        )
        (run / "predictions").mkdir()
        np.savez(run / "predictions/pred_test.npz", allow_pickle=False, **predictions)
        (run / "predictions/metrics.json").write_text(
            json.dumps({**report, "best_step": 100})
        )
        (run / "data_contract.json").write_text(
            json.dumps(
                {"manifest_sha256": dataset.manifest_hash, "test_ids": ["rally_000002"]}
            )
        )
        digest, profile = sha256(checkpoints / "best.ckpt"), evaluation_profile(config)
        write_bundle(
            bundle_path(cache_root(outputs), digest, profile),
            predictions,
            checkpoint=checkpoints / "best.ckpt",
            checkpoint_hash=digest,
            manifest_hash=dataset.manifest_hash,
            profile=profile,
        )
    service = ReviewService(data, outputs, tmp_path / "curated")
    catalog = service.catalog()
    request = ReviewRequest(
        rally="rally_000002",
        manifest_sha256=catalog["manifest_sha256"],
        checkpoint_3d=catalog["default_checkpoints"]["3"],
        **evaluation_profile(raw),
    )
    return service, request

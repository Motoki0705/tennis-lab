"""Replay the pinned coverage-r2 checkpoint and read its original-frame scores."""

from __future__ import annotations

import argparse
import os
import subprocess
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_refiner_3d.events import EVENT_CLASSES
from src.tasks.ball_refiner_3d.inference.segmentation import (
    DEFAULT_PICKING,
    pick_class_event_frames,
)
from src.tasks.ball_refiner_3d.post_training.dataset import (
    SPLIT_COUNTS,
    sha256_file,
    verify_file,
)
from src.tennis_scene.ball_events.annotation import MEIJI_V3_MANIFEST_SHA256
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

PREDICTION_SCHEMA = "event_vlm.coverage_r2_predictions.v1"
PREPARED_SHA256 = "e0c54222f9cfbfde278956e4438d158fe9fa4a17e92ec791b607bac396c24677"
BASE_SHA256 = "b0d4399c23bf77bac115f46027cee545f99a41e9957c4e605f0eeb73ed16bde0"
FUSION_SHA256 = "4b4ff5fccbed9c518d2357908e4e441c50bc2c91064e9857de42fe592c3fe3a4"
EVIDENCE_SHA256 = "90ab19627d55ee89db57f3c03828a90f1ad303fcfccb7ddcf770e20cd2f83929"
EVIDENCE = Path("knowledge/runs/group-i2600-motion-fusion/run-evidence.json")
RUN_NAME = "shared-s42"


def read_scores(
    path: Path, sha256: str, *, clip_id: str, frames: int, fps: float
) -> NDArray[np.float32]:
    """Verify the pinned probability bytes and their class and frame axes."""
    verify_file(path, sha256)
    with np.load(path, allow_pickle=False) as data:
        probability = data["event_probability"]
        if (
            data["clip_id"].item() != clip_id
            or data["fps"].item() != fps
            or data["manifest_sha256"].item() != MEIJI_V3_MANIFEST_SHA256
            or data["prepared_sha256"].item() != PREPARED_SHA256
            or data["event_classes"].tolist() != list(EVENT_CLASSES)
            or not np.array_equal(data["frame"], np.arange(frames))
            or probability.dtype != np.float32
            or probability.shape != (frames, len(EVENT_CLASSES))
            or not np.isfinite(probability).all()
            or np.any((probability < 0) | (probability > 1))
        ):
            raise ValueError(
                f"Invalid coverage-r2 probability grid for {clip_id}: {path}"
            )
        return probability


def _verify_held_out_peaks(
    probability: NDArray[np.float32], saved: NDArray[np.float32], clip_id: str
) -> float:
    original_peaks = pick_class_event_frames(saved)
    replayed_peaks = pick_class_event_frames(probability)
    if any(
        not np.array_equal(original_peaks[kind], replayed_peaks[kind])
        for kind in EVENT_CLASSES
    ):
        raise ValueError(f"Replay changed the archived held-out peaks for {clip_id}")
    return float(np.max(np.abs(probability - saved)))


def replay(prepared: Path, checkpoint: Path, archived_run: Path, output: Path) -> None:
    """Run all 69 feature grids with the fixed #2712 Shared baseline."""
    import torch

    from src.tasks.ball_refiner_3d.model_io.checkpoint import load_checkpoint
    from src.tasks.ball_refiner_3d.models.generators.regression import RegressionRefiner
    from src.tasks.ball_refiner_3d.post_training.dataset import PreparedDataset
    from src.tasks.ball_refiner_3d.post_training.fusion import MotionRefiner
    from src.tasks.ball_refiner_3d.post_training.runner import (
        FrameInputs,
        _restore_fusion,
        _validate_fps,
    )

    evidence = read_pinned_json(EVIDENCE, EVIDENCE_SHA256)
    pins = evidence["runs"][RUN_NAME]["artifacts_sha256"]
    archived = read_pinned_json(archived_run / "run.json", pins["run.json"])
    fusion = archived_run / "best.pt"
    verify_file(fusion, FUSION_SHA256)
    verify_file(checkpoint, BASE_SHA256)
    dataset = PreparedDataset.load(prepared, PREPARED_SHA256, MEIJI_V3_MANIFEST_SHA256)
    splits = dataset.inputs["splits"]
    all_ids = [clip_id for ids in splits.values() for clip_id in ids]
    if (
        {role: len(ids) for role, ids in splits.items()} != SPLIT_COUNTS
        or len(set(all_ids)) != len(all_ids)
        or set(all_ids) != dataset.inputs["clips"].keys()
        or splits != archived["splits"]
        or asdict(DEFAULT_PICKING) != archived["picking"]
    ):
        raise ValueError("Prepared split does not match the coverage-r2 run")

    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    base, metadata = load_checkpoint(checkpoint, torch.device("cpu"))
    if not isinstance(base, RegressionRefiner) or base.config.physics_heads:
        raise ValueError("Require the original regression checkpoint")
    model = MotionRefiner(base, "shared")
    identity = {
        key: archived[key]
        for key in (
            "manifest_sha256",
            "prepared_sha256",
            "checkpoint_sha256",
            "settings",
            "player_features",
            "event_classes",
        )
    }
    epoch = _restore_fusion(model, fusion, identity)
    if epoch != archived["best_epoch"]:
        raise ValueError("Coverage-r2 selected epoch differs from the archived run")
    device = torch.device("cuda")
    model.to(device).eval()

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as working:
        stage = Path(working)
        (stage / "predictions").mkdir()
        files = {}
        held_out_deltas = {}
        with torch.inference_mode():
            for clip_id in sorted(all_ids):
                clip = dataset.clip(clip_id)
                _validate_fps([clip], float(metadata["fps"]))
                inputs = FrameInputs.from_clip(clip).to(device, with_motion=True)
                probability = inputs.predict(model).event_probability[0].cpu().numpy()
                frames = len(clip.motion.ball_valid)
                relative = f"predictions/{clip_id.replace('/', '--')}.npz"
                if clip_id in splits["test"]:
                    saved = read_scores(
                        archived_run / relative,
                        pins[relative],
                        clip_id=clip_id,
                        frames=frames,
                        fps=clip.fps,
                    )
                    held_out_deltas[clip_id] = _verify_held_out_peaks(
                        probability, saved, clip_id
                    )
                path = stage / relative
                np.savez(
                    path,
                    clip_id=clip_id,
                    fps=clip.fps,
                    frame=np.arange(frames, dtype=np.int32),
                    manifest_sha256=MEIJI_V3_MANIFEST_SHA256,
                    prepared_sha256=PREPARED_SHA256,
                    event_classes=EVENT_CLASSES,
                    event_probability=probability,
                )
                files[clip_id] = {"path": relative, "sha256": sha256_file(path)}
        write_json_atomic(
            stage / "manifest.json",
            {
                "schema": PREDICTION_SCHEMA,
                "run": RUN_NAME,
                "epoch": epoch,
                "prepared_sha256": PREPARED_SHA256,
                "prepared_manifest_sha256": MEIJI_V3_MANIFEST_SHA256,
                "base_sha256": BASE_SHA256,
                "fusion_sha256": FUSION_SHA256,
                "archived_run_sha256": pins["run.json"],
                "archived_test_scores_sha256": {
                    clip_id: pins[files[clip_id]["path"]] for clip_id in splits["test"]
                },
                "archived_test_peak_replay_max_abs_delta": held_out_deltas,
                "code_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "torch_version": str(torch.__version__),
                "cuda_version": torch.version.cuda,
                "device": torch.cuda.get_device_name(device),
                "picking": asdict(DEFAULT_PICKING),
                "splits": splits,
                "clips": files,
            },
        )
        stage.rename(output)
    manifest = output / "manifest.json"
    print(f"{sha256_file(manifest)}  {manifest}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--archived-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    replay(
        args.prepared.resolve(),
        args.checkpoint.resolve(),
        args.archived_run.resolve(),
        args.output.resolve(),
    )


if __name__ == "__main__":
    main()

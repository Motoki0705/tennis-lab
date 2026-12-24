"""Turn a completed DPT run into the checkpoint format of the scene pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from src.tasks.ball_detection.checkpoints.temporal import save_torch
from src.tasks.ball_detection.data.selection import TrainingInputs
from src.tasks.ball_detection.inference.x3d_dpt import scene_dpt_input_contract
from src.utils.checksum import dual_sha256


def export_scene_checkpoint(run: Path, output: Path) -> dict[str, Any]:
    """Copy the weights of the last budgeted update and add the pipeline's input contract.

    An interrupted run has no last update and is refused; no other update is chosen.
    """
    if output.exists():
        raise FileExistsError(output)
    if not (run / "COMPLETED.json").is_file():
        raise ValueError(f"{run}: the run has not completed its update budget")
    recipe = json.loads((run / "run.json").read_text())["recipe"]
    latest = json.loads((run / "latest.json").read_text())
    updates = recipe["budget"]["updates"]
    checkpoint = run / latest["checkpoint"]
    if latest["update"] != updates or dual_sha256(checkpoint) != latest["sha256"]:
        raise ValueError(f"{run}: the latest checkpoint is not the intact last update")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    weights = run / f"weights-update-{updates:08d}.pt"
    manifest = run / "evaluation_manifest.json"
    if (
        dual_sha256(weights) != state["artifact_sha256"]
        or dual_sha256(manifest) != recipe["evaluation_manifest_sha256"]
    ):
        raise ValueError(f"{run}: weights or evaluation manifest differ from the run record")
    # The artifact has no spatial size; the images it was trained on define it.
    inputs = TrainingInputs.reopen(json.loads(manifest.read_text())["inputs"])
    sizes = {clip.metadata.image_size for clip in inputs.clips.values()}
    if len(sizes) != 1:
        raise ValueError(f"The scene pipeline needs one image size, found {sorted(sizes)}")
    width, height = sizes.pop()
    artifact = torch.load(weights, map_location="cpu", weights_only=True)
    config = artifact["model_config"]
    artifact["scene_input_contract"] = scene_dpt_input_contract(
        image_size=(height, width), frames=config["frames"], input_channels=config["input_channels"]
    )
    artifact["scene_export_source"] = dict(
        weights_sha256=state["artifact_sha256"],
        full_checkpoint_sha256=latest["sha256"],
        evaluation_manifest_sha256=recipe["evaluation_manifest_sha256"],
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    save_torch(output, artifact)
    return dict(
        checkpoint=str(output), sha256=dual_sha256(output), update=updates,
        seed=recipe["budget"]["seed"], source=artifact["scene_export_source"],
    )

"""Publish only verified completed pose artifacts into the bound dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .dataset import update_entry, validate_pose_arrays
from .images import verify_clip
from .observations import save_approved
from .reviews import load_selection
from .selection import load_campaign
from .storage import clip_root, digest, read_json, verify_record, write_json


def publish(campaign: Path, index: int) -> dict[str, Any]:
    config, plan, store = load_campaign(campaign)
    root = clip_root(campaign, index)
    selected = load_selection(campaign, index)
    receipt = verify_record(root / "pose.json")
    if receipt["status"] != "complete":
        raise ValueError("Cannot publish ungenerated player poses")
    with np.load(root / "poses.npz", allow_pickle=False) as data:
        arrays = dict(data)
    if set(arrays) != {*selected, "keypoints"} or any(
        not np.array_equal(arrays[name], value) for name, value in selected.items()
    ):
        raise ValueError(
            "Pose artifact differs from the approved observation selection"
        )
    points = arrays["keypoints"]
    if (
        points.shape != (*selected["observed"].shape, 17, 3)
        or points.dtype != np.float32
        or not np.isfinite(points).all()
        or points[~selected["observed"]].any()
    ):
        raise ValueError("Invalid generated poses/missing mask")
    entry = plan["clips"][index]
    clip = store.read_clip(entry["clip_id"])
    verify_clip(clip, entry)
    validate_pose_arrays(arrays, clip)
    dataset = Path(config["dataset"])
    manifest = read_json(dataset / "manifest.json")
    if (
        manifest["ball_dataset"] != config["ball_dataset"]
        or manifest["clips"][index]["clip_id"] != entry["clip_id"]
    ):
        raise ValueError("Pose dataset belongs to different images")
    saved = save_approved(
        dataset, clip, root, "boxes", root / "poses.npz", root / "decision.json"
    )
    target = dataset / saved["file"]
    decision = dataset / saved["review_file"]
    provenance = {
        "generation_mode": config["generation_mode"],
        "campaign_identity": read_json(campaign / "identity.json"),
        "pose_receipt_sha256": digest(root / "pose.json"),
        "review_receipt_sha256": digest(root / "review.json"),
        "selection_sha256": digest(root / "selection.npz"),
        "shard_sha256": read_json(root / "input.json")["shard_sha256"],
        "vitpose_sha256": receipt["vitpose_sha256"],
    }
    update_entry(
        dataset,
        index,
        **saved,
        players=len(arrays["player_ids"]),
        provenance=provenance,
    )
    result = {
        "status": "published",
        "file": str(target),
        "pose_crops": receipt["pose_crops"],
        "files": {str(target): digest(target), str(decision): digest(decision)},
    }
    write_json(root / "publication.json", result)
    return result

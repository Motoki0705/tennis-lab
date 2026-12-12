"""Reuse prior approvals only on a content-identical clip of the same source."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.tasks.ball_detection.data.datasets.reader import BallDataset

from .dataset import POSE_SCHEMA, PlayerPoseStore, update_entry
from .observations import contained, raw_directory, save_approved
from .storage import clip_root, digest, read_json, verify_record, write_json


def plan_expansion(
    config: dict[str, Any], entries: list[dict[str, Any]], images: BallDataset
) -> dict[str, int]:
    prior: dict[str, dict[str, Any]] = {}
    if "reuse_dataset" in config:
        source = Path(config["reuse_dataset"])
        if not source.is_absolute():
            raise ValueError("Reuse dataset must be absolute")
        path = contained(source, "manifest.json")
        config["reuse_manifest_sha256"] = digest(path)
        manifest = read_json(path)
        if (
            manifest["schema"],
            manifest["coordinate_system"],
            manifest["ball_dataset"]["name"],
        ) != (POSE_SCHEMA, "stored_jpeg_pixels", images.dataset):
            raise ValueError("Cannot reuse another pose source")
        prior = {c["clip_id"]: c for c in manifest["clips"]}
        if len(prior) != len(manifest["clips"]):
            raise ValueError("Duplicate prior pose IDs")
    counts = dict.fromkeys(
        ("existing", "added", "changed", "reuse", "generate", "skip"), 0
    )
    for entry in entries:
        key = entry["clip_id"]
        old = prior.get(key)
        category = (
            "added"
            if old is None
            else "existing"
            if old["annotation_sha256"] == entry["annotation_sha256"]
            else "changed"
        )
        entry["expansion"] = category
        counts[category] += 1
        entry["action"] = "generate" if entry["selected"] else "skip"
        if (
            old is not None
            and category == "existing"
            and entry["selected"]
            and old["pose_status"] == "approved"
        ):
            PlayerPoseStore.read_approval(source, old, images.read_clip(key))
            entry["action"] = "reuse"
        counts[entry["action"]] += 1
    return counts


def reuse_approved(campaign: Path) -> None:
    from .selection import load_campaign

    config, plan, images = load_campaign(campaign)
    if not plan["expansion"]["reuse"]:
        return
    source = Path(config["reuse_dataset"])
    path = contained(source, "manifest.json")
    if digest(path) != config["reuse_manifest_sha256"]:
        raise ValueError("Frozen pose manifest changed")
    prior = {c["clip_id"]: c for c in read_json(path)["clips"]}
    dataset = Path(config["dataset"])
    for entry in plan["clips"]:
        if entry["action"] != "reuse":
            continue
        index, key = entry["index"], entry["clip_id"]
        receipt = clip_root(campaign, index) / "publication.json"
        if receipt.exists():
            verify_record(receipt)
            PlayerPoseStore(dataset, images).read_clip(key)
            continue
        old = prior[key]
        camera = images.read_clip(key)
        result = PlayerPoseStore.read_approval(source, old, camera)
        assert result.adopted is not None
        saved = save_approved(
            dataset,
            camera,
            raw_directory(source, key),
            old["raw_kind"],
            contained(source, old["file"]),
            contained(source, old["review_file"]),
        )
        update_entry(
            dataset,
            index,
            **saved,
            players=len(result.adopted["player_ids"]),
            provenance={"manifest_sha256": config["reuse_manifest_sha256"]},
        )
        write_json(
            receipt,
            {
                "status": "published",
                "reused": True,
                "files": {
                    str(dataset / saved["file"]): saved["sha256"],
                    str(dataset / saved["review_file"]): saved["review_sha256"],
                },
            },
        )

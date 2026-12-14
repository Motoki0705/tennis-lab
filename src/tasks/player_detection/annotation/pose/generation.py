from __future__ import annotations

import gc
import os
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import copy_raw, update_entry
from .images import verify_clip
from .selection import load_campaign
from .storage import (
    clip_root,
    digest,
    lock,
    read_json,
    verify_record,
    write_json,
    write_npz,
)


def _cached_chunk(path: Path) -> bool:
    receipt = path.with_suffix(".json")
    if not receipt.exists():
        return False
    verify_record(receipt)
    return True


def _save_chunk(path: Path, *, seconds: float = 0.0, **arrays: Any) -> None:
    write_npz(path, **arrays)
    write_json(
        path.with_suffix(".json"),
        {"seconds": seconds, "files": {path.name: digest(path)}},
    )


def verify_generation(path: Path) -> dict[str, Any]:
    """Verify a generation receipt used to continue the current campaign."""
    from src.tasks.player_association.appearance.encoders import (
        CLIP_REID_NORMALIZATION_VERSION,
    )

    record: dict[str, Any] = verify_record(path)
    if record.get("clip_reid_normalization") != CLIP_REID_NORMALIZATION_VERSION:
        raise ValueError(
            f"CLIP-ReID normalization version differs in {path}; "
            "start a new campaign with the pinned corrected bbox input"
        )
    return record


def _save_raw(directory: Path, root: Path, index: int, clip_id: str) -> None:
    entry = read_json(directory / "manifest.json")["clips"][index]
    if entry["clip_id"] != clip_id:
        raise ValueError("Pose manifest no longer matches the campaign")
    if entry["pose_status"] in ("tracking_pending", "tracking_failed"):
        update_entry(
            directory,
            index,
            pose_status="review_pending",
            **copy_raw(directory, root, clip_id, "boxes"),
        )


def generate_clip(campaign: Path, index: int) -> None:
    """Track pinned corrected boxes; detection is never repeated here."""
    if (
        not os.environ.get("TENNIS_RUN_ID")
        or os.environ.get("TENNIS_GPU_RESOURCE") != "all"
    ):
        raise RuntimeError(
            "CUDA generation must run in an exclusive shared training-queue job"
        )
    import torch

    from src.tasks.base.annotation.artifacts import (
        file_reference,
        read_document,
        verify_reference,
    )
    from src.tasks.base.annotation.contracts import ArtifactRef
    from src.tasks.base.annotation.paths import AnnotationLayout
    from src.tasks.person_tracking.features import FeatureExtractor, UnpromptedEncoder
    from src.tasks.person_tracking.strongsort_offline import AFLink
    from src.tasks.player_association.appearance.encoders import (
        CLIP_REID_NORMALIZATION_VERSION,
        CLIP_REID_PROFILE,
        ClipReIDEncoder,
    )

    from .corrected import TrackingModels, TrackingReceipt, load_input, track_corrected

    config, plan, store = load_campaign(campaign)
    entry = plan["clips"][index]
    if not entry["selected"]:
        raise ValueError("Cannot generate a skipped clip")
    if (
        "corrected_inputs" not in config
        or entry["clip_id"] not in config["corrected_inputs"]
    ):
        raise ValueError(
            "Tracking requires a pinned corrected bbox input for this clip"
        )
    layout = AnnotationLayout.production(Path(config["project_root"]))
    reference = ArtifactRef.model_validate(config["corrected_inputs"][entry["clip_id"]])
    inputs = load_input(layout, reference)
    if (
        inputs.images.digest != store.digest
        or inputs.clip.metadata.clip_id != entry["clip_id"]
    ):
        raise ValueError("Corrected bbox input belongs to different images")
    verify_clip(inputs.clip, entry)
    root = clip_root(campaign, index)
    with lock(root / "generation.lock", blocking=False):
        if (root / "generation.json").exists():
            existing = verify_generation(root / "generation.json")
            if existing["corrected_input"] != reference.model_dump(mode="json"):
                raise ValueError("Tracking input revision changed")
            receipt = read_document(
                layout,
                ArtifactRef.model_validate(existing["tracking"]),
                TrackingReceipt,
            )
            if receipt.clip_reid_normalization != CLIP_REID_NORMALIZATION_VERSION:
                raise ValueError(
                    "Generation references a different CLIP-ReID normalization; start a new campaign"
                )
            _save_raw(Path(config["dataset"]), root, index, entry["clip_id"])
            return
        for name in ("clip_reid", "aflink"):
            if digest(Path(config["assets"][name])) != config["asset_hashes"][name]:
                raise ValueError(f"Planned tracking weight changed: {name}")
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(
            float(config["cuda_memory_fraction"])
        )
        encoder = ClipReIDEncoder(
            CLIP_REID_PROFILE, Path(config["assets"]["clip_reid"]), "cuda"
        )
        extractor = FeatureExtractor(None, UnpromptedEncoder(encoder, 1280))
        started = time.monotonic()
        models = TrackingModels(
            **{
                name: file_reference(
                    layout, Path(config["assets"][name]), role="checkpoint"
                )
                for name in ("clip_reid", "aflink")
            }
        )
        tracking_ref = track_corrected(
            layout,
            reference,
            models=models,
            extractor=extractor,
            aflink=AFLink(Path(config["assets"]["aflink"])),
        )
        receipt = read_document(layout, tracking_ref, TrackingReceipt)
        with np.load(
            verify_reference(layout, receipt.tracks), allow_pickle=False
        ) as archive:
            raw = dict(archive)
        write_npz(root / "tracks.npz", **raw)
        write_json(
            root / "input.json",
            {
                "clip_id": entry["clip_id"],
                "shard_sha256": inputs.shard.digest,
                "corrected_input": reference.model_dump(mode="json"),
            },
        )
        write_json(
            root / "generation.json",
            {
                "status": "complete",
                "stage": "tracking",
                "generation_mode": config["generation_mode"],
                "all_detections": receipt.observations,
                "detector_calls": 0,
                "pose_crops": 0,
                "seconds": time.monotonic() - started,
                "clip_id": entry["clip_id"],
                "frame_count": len(inputs.clip),
                "raw_tracks": len(raw["track_ids"]),
                "corrected_input": reference.model_dump(mode="json"),
                "tracking": tracking_ref.model_dump(mode="json"),
                "clip_reid_normalization": receipt.clip_reid_normalization,
                "tracking_profile": receipt.profile,
                "unassigned_rows": list(receipt.unassigned_rows),
                "source_track_ids": receipt.source_track_ids,
                "link_candidates": receipt.link_candidates,
                "synthetic_poses_used": False,
                "files": {
                    name: digest(root / name) for name in ("tracks.npz", "input.json")
                },
            },
        )
        _save_raw(Path(config["dataset"]), root, index, entry["clip_id"])
        del encoder, extractor
        gc.collect()
        torch.cuda.empty_cache()


def record_failure(campaign: Path, index: int) -> None:
    config, plan, _ = load_campaign(campaign)
    if (
        0 <= index < len(plan["clips"])
        and plan["clips"][index]["selected"]
        and not (clip_root(campaign, index) / "generation.json").exists()
    ):
        update_entry(Path(config["dataset"]), index, pose_status="tracking_failed")
    write_json(
        clip_root(campaign, index) / "exception.json", {"error": traceback.format_exc()}
    )

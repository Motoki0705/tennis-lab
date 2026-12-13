from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

from src.tasks.ball_detection.data.datasets.reader import BallDataset, CameraClip

from .images import check_binding, clip_identity, dataset_binding
from .reader import POSE_SCHEMA
from .storage import digest, read_json, write_json


def presence(clip: CameraClip, threshold: float) -> dict[str, Any]:
    """Keep uncertain observations and count at most one occurrence per target frame."""
    if not 0 <= threshold <= 1:
        raise ValueError("Presence threshold must lie in [0,1]")
    target = reviewed = present = observed = unresolved = 0
    for sample in clip:
        if not sample.is_target:
            continue
        target += 1
        if sample.reviewed is not True:
            continue
        reviewed += 1
        kinds = {
            point.kind
            for point in sample.balls
            if point.reported_visibility != "out_of_frame"
        }
        present += bool(kinds - {"out_of_frame"})
        observed += "observed" in kinds
        unresolved += "unresolved" in kinds
    if target != reviewed:
        selected, reason = True, "unreviewed_target_frames_retained"
    elif not reviewed:
        selected, reason = False, "no_target_frames"
    else:
        selected = Fraction(present, reviewed) > Fraction(str(threshold))
        reason = (
            "presence_above_threshold" if selected else "presence_at_or_below_threshold"
        )
    return dict(
        target_frames=target,
        reviewed_target_frames=reviewed,
        unreviewed_target_frames=target - reviewed,
        present_frames=present,
        presence_rate=present / reviewed if reviewed else None,
        observed_frames=observed,
        unresolved_frames=unresolved,
        selected=selected,
        reason=reason,
    )


def presence_counts(images: BallDataset, threshold: float) -> list[dict[str, Any]]:
    result = []
    for index, meta in enumerate(images.clips):
        clip = images.read_clip(meta.clip_id)
        result.append(
            {"index": index, **clip_identity(clip), **presence(clip, threshold)}
        )
    return result


def initialize(campaign: Path, config: dict[str, Any]) -> dict[str, Any]:
    from .expansion import plan_expansion

    config = dict(config)
    config.setdefault("generation_mode", "review_then_pose.v1")
    if config["generation_mode"] != "review_then_pose.v1":
        raise ValueError(
            "New campaigns require explicit review_then_pose.v1 generation"
        )
    if campaign.exists():
        raise FileExistsError(campaign)
    if "store" in config or "store_hashes" in config:
        raise ValueError(
            "Specify source and image_root to select a single image dataset"
        )
    dataset = Path(config["dataset"])
    image_root = Path(config["image_root"])
    if (
        not dataset.is_absolute()
        or not campaign.is_absolute()
        or not image_root.is_absolute()
    ):
        raise ValueError("Campaign, dataset and image paths must be absolute")
    if dataset.resolve().is_relative_to(
        image_root.resolve()
    ) or campaign.resolve().is_relative_to(image_root.resolve()):
        raise ValueError("Pose outputs must not overwrite the image dataset")
    if dataset.exists():
        raise FileExistsError(dataset)
    images = BallDataset(image_root, config["source"])
    clips = presence_counts(images, float(config["presence_threshold"]))
    expansion = plan_expansion(config, clips, images)
    config["ball_dataset"] = dataset_binding(images)
    config["asset_hashes"] = {
        name: digest(Path(value))
        for name, value in config["assets"].items()
        if name != "dino_repository"
    }
    config["asset_stats"] = {
        name: [
            Path(config["assets"][name]).stat().st_size,
            Path(config["assets"][name]).stat().st_mtime_ns,
        ]
        for name in config["asset_hashes"]
    }
    project = Path(config["project_root"])
    folders = [
        project / "src/tasks/player_detection/annotation/pose",
        project / "src/tasks/person_tracking",
        project / "src/tasks/player_association",
        project / "src/submodules",
    ]
    config["code_hashes"] = {
        str(p): digest(p) for folder in folders for p in sorted(folder.rglob("*.py"))
    }
    instruction = project / "src/tasks/player_detection/annotation/pose/WORKER.md"
    if instruction.exists():
        config["code_hashes"][str(instruction)] = digest(instruction)
    plan = {
        "schema": "player_detection.pose_plan",
        "generation_mode": config["generation_mode"],
        "expansion": expansion,
        "clips": clips,
        "selected_clips": sum(c["selected"] for c in clips),
        "selected_frames": sum(c["frame_count"] for c in clips if c["selected"]),
        "presence_definition": "only explicitly reviewed targets count; exclude out_of_frame kinds and reports; retain clips with any unreviewed target",
        "court_policy": "disabled; all human tracks reviewed by GPT",
        "threshold": config["presence_threshold"],
    }
    campaign.mkdir(parents=True)
    write_json(campaign / "config.json", config)
    write_json(campaign / "plan.json", plan)
    write_json(
        campaign / "identity.json",
        {
            "config_sha256": digest(campaign / "config.json"),
            "plan_sha256": digest(campaign / "plan.json"),
        },
    )
    write_json(campaign / "generation_status.json", {"status": "pending"})
    write_json(campaign / "review_status.json", {"status": "pending"})
    write_json(campaign / "pose_status.json", {"status": "pending"})
    write_json(
        dataset / "manifest.json",
        {
            "schema": POSE_SCHEMA,
            "coordinate_system": "stored_jpeg_pixels",
            "ball_dataset": config["ball_dataset"],
            "court_policy": "disabled",
            "status": "partial" if plan["selected_clips"] else "complete",
            "clips": [
                {
                    **c,
                    "pose_status": "reuse_pending"
                    if c["action"] == "reuse"
                    else "tracking_pending"
                    if c["selected"]
                    else "skipped",
                }
                for c in clips
            ],
        },
    )
    return plan


def load_campaign(
    campaign: Path,
) -> tuple[dict[str, Any], dict[str, Any], BallDataset]:
    config = read_json(campaign / "config.json")
    for name in ("config", "plan"):
        if (
            digest(campaign / f"{name}.json")
            != read_json(campaign / "identity.json")[f"{name}_sha256"]
        ):
            raise ValueError(f"Campaign {name} changed")
    for filename, expected in config["code_hashes"].items():
        if digest(Path(filename)) != expected:
            raise ValueError(f"Campaign code/instructions changed: {filename}")
    images = BallDataset(Path(config["image_root"]), config["source"])
    check_binding(images, config["ball_dataset"])
    return config, read_json(campaign / "plan.json"), images

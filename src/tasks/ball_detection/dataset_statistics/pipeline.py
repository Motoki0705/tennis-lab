"""CPU-only dataset statistics; no model execution or label mutation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from src.tasks.ball_detection.data.datasets.reader import BallDataset
from src.tasks.ball_detection.data.windows.intervals import (
    PlayIntervalConfig,
    mask_intervals,
)
from src.tasks.player_detection.annotation.pose.reader import PlayerPoseStore
from src.utils.checksum import dual_sha256

from .aggregation import aggregate
from .configuration import StatisticsConfig
from .contracts import ClipInput, Measurements
from .inputs import read_clip
from .metrics import annotations as annotation_metrics
from .metrics import gaps, interpolation, motion, pose, spatial, windows
from .scopes import scope_masks, selections
from .summaries import serialize


def compute_clip_statistics(
    data: ClipInput, config: StatisticsConfig
) -> tuple[dict[str, Any], dict[str, Measurements]]:
    choices = selections(data, config)
    values = pose.signals(data, config)
    measurements = {}
    scopes = scope_masks(data, choices[config.scope_stride])
    for name, mask in scopes.items():
        metrics = annotation_metrics.compute(data, mask)
        for block in (
            gaps.compute(data, mask),
            interpolation.compute(data, mask),
            spatial.compute(data, mask, config),
            motion.compute(data, mask, config),
            pose.compute(data, mask, config, values),
        ):
            metrics.merge(block)
        measurements[name] = metrics
    measurements["windows"] = windows.compute(data, choices, config, values)
    xy = spatial.normalized_xy(data)
    report = dict(
        clip=dict(
            **data.clip.model_dump(mode="json"),
            source=data.clip.dataset,
            split=data.split,
            group_id=data.clip.recording_id,
        ),
        scopes={name: serialize(m) for name, m in measurements.items()},
        intervals={name: mask_intervals(mask) for name, mask in scopes.items()},
        times=data.states.times.tolist(),
        trajectory=[
            [i, float(p[0]), float(p[1])]
            for i, p in enumerate(xy)
            if data.states.visible_observation[i]
        ],
        original_annotation=asdict(data.details),
        pose_availability=data.pose_reason or "available",
        boundary_frames=np.flatnonzero(data.breaks).tolist(),
    )
    return report, measurements


def compute_dataset_statistics(
    store: BallDataset,
    clip_ids: Sequence[str],
    config: StatisticsConfig,
    *,
    data_root: Path,
    pose_directory: Path | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    config.validate()
    if not clip_ids or len(set(clip_ids)) != len(clip_ids):
        raise ValueError("Select a nonempty, unique list of catalogued clips")
    store = BallDataset(store.root, store.dataset, expected_digest=store.digest)
    if pose_directory is not None and not pose_directory.resolve().is_relative_to(
        data_root.resolve()
    ):
        raise ValueError("Pose dataset outside data root")
    if pose_directory is not None:
        manifest = pose_directory / "manifest.json"
        if not manifest.resolve().is_relative_to(pose_directory.resolve()):
            raise ValueError("Pose manifest outside pose directory")
        pose_identity = dual_sha256(manifest)
    else:
        pose_identity = None
    pose_reader = PlayerPoseStore(pose_directory, store) if pose_directory else None
    reports: dict[str, Any] = {}
    raw: dict[str, dict[str, Measurements]] = {}
    for index, clip_id in enumerate(clip_ids):
        data = read_clip(store.read_clip(clip_id), pose_reader)
        reports[clip_id], raw[clip_id] = compute_clip_statistics(data, config)
        if progress is not None:
            progress(index + 1, len(clip_ids))
    groups: dict[str, list[str]] = {"all": list(clip_ids)}
    group_memberships: dict[str, set[str]] = {}
    for clip_id in clip_ids:
        clip = store.metadata(clip_id)
        split = store.split_of(clip_id)
        for key in (
            f"source/{clip.dataset}",
            f"split/{split}",
            f"source_split/{clip.dataset}/{split}",
        ):
            groups.setdefault(key, []).append(clip_id)
        group = (
            clip.clip_id.rsplit("/", 1)[0]
            if clip.dataset == "meiji" and clip.recording_kind == "4cam"
            else clip.recording_id
        )
        group_memberships.setdefault(f"{clip.dataset}/{group}", set()).add(split)
    aggregates = {
        key: {
            scope: aggregate([raw[c][scope] for c in members])
            for scope in next(iter(raw.values()))
        }
        for key, members in groups.items()
    }
    try:
        BallDataset(store.root, store.dataset, expected_digest=store.digest)
    except (OSError, ValueError) as error:
        raise ValueError("Dataset changed during statistics computation") from error
    if (
        pose_directory is not None
        and dual_sha256(pose_directory / "manifest.json") != pose_identity
    ):
        raise ValueError("Pose approval manifest changed during statistics computation")
    payload: dict[str, Any] = dict(
        schema="ball_dataset_statistics.v1",
        config=config.to_dict(),
        selection=asdict(PlayIntervalConfig(window_stride=config.scope_stride)),
        identity=dict(
            dataset=store.dataset,
            root=str(store.root),
            digest=store.digest,
            pose_manifest_sha256=pose_identity,
            clip_ids_sha256=hashlib.sha256(
                json.dumps(sorted(clip_ids)).encode()
            ).hexdigest(),
        ),
        clip_count=len(clip_ids),
        independent_videos=len(group_memberships),
        split_overlap={
            k: sorted(v) for k, v in group_memberships.items() if len(v) > 1
        },
        raw_annotation_availability=dict(
            Counter(
                report["original_annotation"]["availability"]
                for report in reports.values()
            )
        ),
        pose_available_clips=sum(
            report["pose_availability"] == "available" for report in reports.values()
        ),
        groups=aggregates,
        clips=reports,
        limitations=[
            "Annotation boundaries mix hits, bounces and cuts; undetected cuts remain possible.",
            "Durations at the final frame and timestamp jumps use nominal FPS.",
            "Pose flags are heuristics; no annotations, poses or training masks are changed.",
            "Model accuracy and camera position are not inferred as ground truth.",
        ],
    )
    # Catch nonfinite values at this one outward boundary, never emit NaN JSON.
    json.dumps(payload, allow_nan=False)
    return payload

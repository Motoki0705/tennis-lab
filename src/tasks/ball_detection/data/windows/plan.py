"""Pin the selection and computed window identities, never save training labels."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.configuration import require_external_outputs
from src.tasks.ball_detection.data.datasets.contracts import SPLITS
from src.tasks.ball_detection.data.datasets.reader import CameraClip, ImageRef
from src.tasks.ball_detection.data.selection import SelectedClip, TrainingInputs
from src.tasks.ball_detection.data.teacher import Policy, teacher
from src.tasks.ball_detection.data.windows.all_frames import (
    LABEL_KINDS,
    AllFrameWindowConfig,
    FrameAxis,
    common_intervals,
    evaluation_windows,
    owner_starts,
    training_packs,
)
from src.tasks.ball_detection.data.windows.teacher_frames import TeacherFrames
from src.utils.io import save_json_atomic

ALL_FRAME_MANIFEST_SCHEMA = "ball_dataset_windows"


@dataclass(frozen=True)
class TemporalTargets:
    axis: FrameAxis
    images: tuple[ImageRef, ...]
    codes: NDArray[np.uint8]
    pts: NDArray[np.int64]
    uv: NDArray[np.float32]
    occlusion: list[bool | None]


def temporal_targets(inputs: TrainingInputs, key: str) -> TemporalTargets:
    return clip_targets(inputs.read_clip(key), inputs.clips[key], inputs.selection.teacher)


def clip_targets(clip: CameraClip, selected: SelectedClip, policy: Policy) -> TemporalTargets:
    """Compute the same stored-pixel targets for training and augmentation previews."""
    samples = list(clip)
    target = np.array([sample.is_target for sample in samples], dtype=np.bool_)
    pts = np.array([sample.pts for sample in samples], dtype=np.int64)
    times = (pts - pts[0]).astype(np.float64) * float(clip.time_base)
    codes: NDArray[np.uint8] = np.zeros(len(clip), dtype=np.uint8)
    uv: NDArray[np.float32] = np.zeros((len(clip), 2), dtype=np.float32)
    occlusion: list[bool | None] = [None] * len(clip)
    # Reproduce the original float32 denominator and float64 division.
    denominator = (
        np.asarray(clip.metadata.image_size, np.float64) - 1
        if selected.endpoints
        else selected.scale * (np.asarray(clip.metadata.native_size, np.float32) - 1)
    )
    for i, sample in enumerate(samples):
        label = teacher(
            sample,
            entry="temporal",
            policy=policy,
            endpoints=selected.endpoints,
            pseudo_labels=selected.pseudo_labels,
        )
        if label.position_valid:
            codes[i] = 1 if label.observed_xy is not None else 4
            occlusion[i] = sample.balls[0].occluded
            uv[i] = np.asarray(label.points[0], np.float64) / denominator
        elif label.absence is not None:
            codes[i] = LABEL_KINDS.index(label.absence)
    return TemporalTargets(
        FrameAxis(target, times),
        tuple(s.image for s in samples),
        codes,
        pts,
        uv,
        occlusion,
    )


def window_uv(
    uv: NDArray[np.float32], native_size: tuple[int, int], *, endpoints: bool
) -> NDArray[np.float32]:
    """Project validated width-ratio targets onto the native pixel-centre grid.

    The window reader and the augmentation preview share this step, so both see
    the targets the long-sequence model trains on.
    """
    if not np.isfinite(uv).all() or (uv < 0).any():
        raise ValueError("Ball coordinates must be finite and non-negative")
    if (uv > 1).any():
        if endpoints or min(native_size) <= 1:
            raise ValueError("Ball coordinates outside the native image")
        # The reader checks the half-open bounds in pixel space. Reconstructing
        # an upper bound from native_size would round differently from the
        # scaled float32 denominator in clip_targets and reject valid subpixels.
        return np.minimum(uv, 1.0)
    return uv


def build_records(
    inputs: TrainingInputs,
    config: AllFrameWindowConfig,
    *,
    split: str | None = None,
    targets: dict[str, TemporalTargets] | None = None,
    teacher_frames: TeacherFrames | None = None,
) -> list[dict[str, Any]]:
    records = []
    for key, selected in sorted(inputs.clips.items()):
        if split is not None and selected.split != split:
            continue
        data = temporal_targets(inputs, key)
        if teacher_frames is not None:
            data = teacher_frames.restrict(key, data)
        spans = common_intervals(data.axis, config)
        if not spans:
            continue
        if targets is not None:
            targets[key] = data
        clip = selected.metadata
        records.append(
            dict(
                clip=dict(
                    clip_id=key,
                    split=selected.split,
                    source=selected.source,
                    fps=clip.fps,
                ),
                common_intervals=spans,
                codes=data.codes,
                rgb_shard_sha256=inputs.datasets[clip.dataset].shard_digest(key),
                packs=training_packs(
                    spans,
                    data.codes,
                    config,
                    require_position=selected.split == "train",
                ),
            )
        )
    if not records:
        raise ValueError("No common all-frame intervals in the selected datasets")
    return records


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def manifest_summaries(
    records: list[dict[str, Any]], config: AllFrameWindowConfig, mode: str
) -> dict[str, Any]:
    """Frame keys use exact FPS; the full common and known-teacher sets are distinct."""
    result: dict[str, Any] = {}
    for split in SPLITS:
        names = (
            "common_intervals",
            "target_identity",
            "teacher_identity",
            "scored_frame",
            "training_packs",
        )
        digests = {name: hashlib.sha256() for name in names}
        owner_digest = hashlib.sha256()
        counts = dict.fromkeys(LABEL_KINDS, 0)
        interval_count = pack_count = window_count = clip_count = 0
        for record in records:
            clip = record["clip"]
            if clip["split"] != split:
                continue
            clip_count += 1
            clip_id = clip["clip_id"]
            intervals = [tuple(span) for span in record["common_intervals"]]
            codes = record["codes"]
            digests["common_intervals"].update(
                (_json([clip_id, intervals]) + "\n").encode()
            )
            interval_count += len(intervals)
            fps = str(Fraction(clip["fps"]))
            for a, b in intervals:
                for f in range(a, b):
                    key = [clip_id, f, 1, fps]
                    line = (_json(key) + "\n").encode()
                    digests["target_identity"].update(line)
                    digests["teacher_identity"].update(
                        (_json([*key, int(codes[f])]) + "\n").encode()
                    )
                    if codes[f]:
                        digests["scored_frame"].update(line)
                for name, count in zip(
                    LABEL_KINDS,
                    np.bincount(codes[a:b], minlength=len(LABEL_KINDS)),
                    strict=True,
                ):
                    counts[name] += int(count)
                if mode == "evaluation":
                    owner_digest.update(
                        (
                            _json(
                                [
                                    clip_id,
                                    a,
                                    b,
                                    owner_starts(a, b, config.window_length).tolist(),
                                ]
                            )
                            + "\n"
                        ).encode()
                    )
            packs = record["packs"]
            pack_count += len(packs)
            for pack in packs:
                digests["training_packs"].update(
                    (
                        _json([clip_id, pack["start"], config.pack_length]) + "\n"
                    ).encode()
                )
            window_count += (
                len(record["windows"])
                if mode == "evaluation"
                else len(packs) * (config.pack_length // config.window_length)
            )
        result[split] = dict(
            **{
                f"{name}_sha256": digest.hexdigest() for name, digest in digests.items()
            },
            counts=dict(
                clips=clip_count,
                intervals=interval_count,
                frames=sum(counts.values()),
                scored_frames=sum(counts.values()) - counts["masked"],
                packs=pack_count,
                windows=window_count,
                **counts,
            ),
        )
        if mode == "evaluation":
            result[split]["owner_identity_sha256"] = owner_digest.hexdigest()
    return result


def prepare_windows(
    inputs: TrainingInputs,
    output: Path,
    *,
    configs: Sequence[AllFrameWindowConfig],
    teacher_frames: TeacherFrames | None = None,
) -> None:
    if not configs or len({c.window_length for c in configs}) != len(configs):
        raise ValueError("Declare distinct window lengths")
    if any(
        asdict(c) | {"window_length": configs[0].window_length} != asdict(configs[0])
        for c in configs
    ):
        raise ValueError("All T must share common interval and pack parameters")
    if not output.is_absolute():
        raise ValueError("Use a new absolute output outside the input datasets")
    require_external_outputs(inputs.roots.values(), output)
    if teacher_frames is not None:
        teacher_frames.check(inputs)
    output.mkdir(parents=True, exist_ok=False)
    incomplete = output / "PREPARATION_INCOMPLETE"
    incomplete.touch()
    records = build_records(inputs, configs[0], teacher_frames=teacher_frames)
    clips = [
        dict(clip=r["clip"], rgb_shard_sha256=r["rgb_shard_sha256"]) for r in records
    ]
    for config in configs:
        for mode in ("train", "evaluation"):
            if mode == "evaluation":
                for record in records:
                    record["windows"] = evaluation_windows(
                        record["common_intervals"], config.window_length
                    )
            plan = dict(
                schema=ALL_FRAME_MANIFEST_SCHEMA,
                inputs=inputs.snapshot(),
                mode=mode,
                input_kind="mdd_only",
                config=asdict(config),
                clips=clips,
                summaries=manifest_summaries(records, config, mode),
            )
            if teacher_frames is not None:
                plan["teacher_frames"] = teacher_frames.model_dump(mode="json")
            save_json_atomic(plan, output / f"{mode}_T{config.window_length}.json")
    TrainingInputs.reopen(inputs.snapshot())
    incomplete.unlink()

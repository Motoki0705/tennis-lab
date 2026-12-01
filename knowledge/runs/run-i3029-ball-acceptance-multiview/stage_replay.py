"""Attribute the C9 acceptance losses and score every condition on its windows."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from diagnose import CAMERAS, RADIUS_PX, SCOPES, STAGES
from numpy.typing import NDArray
from replay_candidates import CONDITIONS, CONTROLS, ChunkResult
from replay_inputs import ReferenceClip, ball_samples, require_pin
from src.tennis_scene.evaluation.ball3d.acceptance import (
    AcceptanceStage,
    first_acceptance_losses,
)

from src.tennis_scene.evaluation.ball3d.coverage import (
    BallSamples,
    FrameInterval,
    TimedBall,
    match_donor_frames,
    sample_ball,
)
from src.tennis_scene.evaluation.ball3d.stages import (
    MissingStage,
    ReferenceSource,
    StageMeasurements,
    match_view,
    measure_stages,
)
from src.utils.checksum import dual_sha256

SPLITS = ("train", "val", "train_val")


@dataclass(frozen=True, slots=True)
class ClipEvidence:
    clip: ReferenceClip
    arrays: dict[str, NDArray]
    accepted: dict[str, NDArray[np.bool_]]
    views: NDArray[np.uint8]
    frames: NDArray[np.uint8]


def load_evidence(
    root: Path,
    report: Mapping[str, Any],
    references: Sequence[ReferenceClip],
    intervals: Sequence[FrameInterval],
) -> list[ClipEvidence]:
    pins = report["clip_evidence"]
    if (
        set(pins) != {clip.observations.clip_id for clip in references}
        or tuple(report["camera_order"]) != CAMERAS
        or tuple(report["window_order"]) != SCOPES
        or report["radius_px"] != RADIUS_PX
    ):
        raise ValueError(
            "C9 evidence disagrees with the frozen camera, clip or window inventory"
        )
    result = []
    for clip in references:
        key = clip.observations.clip_id
        pin = pins[key]
        path = root / "frames" / f"{key.rsplit('/', 1)[-1]}.npz"
        require_pin(path, pin["sha256"])
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        time = clip.times[arrays["frame"]]
        donor, frame = match_donor_frames(intervals, time)
        if (
            clip.split != pin["split"]
            or not np.array_equal(time, arrays["time_sec"])
            or not np.array_equal(donor, arrays["donor"])
            or not np.array_equal(frame, arrays["donor_frame"])
            or arrays["candidate"].shape != (len(CAMERAS), len(frame))
        ):
            raise ValueError(f"{key}: C9 and C7 frame axes disagree")
        result.append(
            ClipEvidence(
                clip,
                arrays,
                {
                    name: np.zeros_like(arrays["candidate"])
                    for name in (*CONTROLS, *CONDITIONS)
                },
                np.zeros_like(arrays["candidate"], dtype=np.uint8),
                np.zeros(len(frame), np.uint8),
            )
        )
    return result


def audit_chunk(
    index: int, prediction: ChunkResult, clips: Sequence[ClipEvidence]
) -> None:
    for clip in clips:
        values = clip.arrays
        rows = np.flatnonzero(values["donor"] == index)
        if not len(rows):
            continue
        local = values["donor_frame"][rows]
        reference = values["xy_reference_px"][:, rows]
        candidates_px = prediction.candidates.uv_px[:, local]
        valid = prediction.candidates.valid[:, local]
        near = valid & (
            np.linalg.norm(candidates_px - reference[:, :, None], axis=-1) < RADIUS_PX
        )
        if not np.array_equal(near.any(axis=-1), values["candidate"][:, rows]):
            raise ValueError(
                f"{clip.clip.observations.clip_id}: C10 candidate mask differs from C9"
            )

        stages = []
        for view, control in enumerate(prediction.control_views):
            selected = control.argmax_slots[local]
            for name, readout in zip(
                CONTROLS, (control.baseline, control.score_020), strict=True
            ):
                match = match_view(
                    reference[view],
                    candidates_px[view],
                    valid[view],
                    selected,
                    readout.before[local],
                    readout.after[local],
                    readout.observed[local],
                    RADIUS_PX,
                )
                clip.accepted[name][view, rows] = match.accepted
            raw_near = (
                np.linalg.norm(control.raw_px[local] - reference[view], axis=-1)
                < RADIUS_PX
            )
            post_near = (
                np.linalg.norm(control.baseline.after[local] - reference[view], axis=-1)
                < RADIUS_PX
            )
            stages.append(
                (
                    (near[view] & selected).any(axis=-1) & raw_near,
                    control.threshold[local],
                    control.gate[local],
                    control.baseline.observed[local],
                    post_near,
                )
            )

        top, threshold, gate, consensus, loess = np.asarray(stages).transpose(1, 0, 2)
        loss = first_acceptance_losses(
            near.any(axis=-1),
            top_score=top,
            score_threshold=threshold,
            linear_gate=gate,
            consensus=consensus,
            loess=loess,
        )
        if not np.array_equal(
            loss.accepted, values["accepted"][:, rows]
        ) or not np.array_equal(loss.accepted, clip.accepted["baseline"][:, rows]):
            raise ValueError(
                f"{clip.clip.observations.clip_id}: C10 acceptance differs from C9"
            )
        use = values["missing_stage"][rows] == MissingStage.ACCEPTANCE_2D
        clip.views[:, rows[use]] = loss.view_stage[:, use]
        clip.frames[rows[use]] = loss.pair_stage[use]

        for name, slots in prediction.selections.items():
            chosen = slots[:, local]
            position = np.maximum(chosen, 0)[..., None]
            clip.accepted[name][:, rows] = (chosen >= 0) & np.take_along_axis(
                near, position, axis=2
            )[..., 0]


def summarize_acceptance(clips: Sequence[ClipEvidence]) -> dict[str, Any]:
    result = {}
    for split in SPLITS:
        group = [
            item for item in clips if split == "train_val" or item.clip.split == split
        ]
        frame_count = view_count = 0
        for clip in group:
            scoped = clip.arrays["missing_stage"] == MissingStage.ACCEPTANCE_2D
            lost = scoped[None] & clip.arrays["candidate"] & ~clip.arrays["accepted"]
            if not np.array_equal(clip.frames > 0, scoped) or not np.array_equal(
                clip.views > 0, lost
            ):
                raise ValueError(
                    f"{clip.clip.observations.clip_id}: first losses do not partition C9 acceptance"
                )
            frame_count += int(scoped.sum())
            view_count += int(lost.sum())
        stages = {
            stage.name.lower(): {
                "frames": sum(int((clip.frames == stage).sum()) for clip in group),
                "views": sum(int((clip.views == stage).sum()) for clip in group),
            }
            for stage in AcceptanceStage
            if stage != AcceptanceStage.NONE
        }
        result[split] = {"frames": frame_count, "views": view_count, "stages": stages}
    return result


def error_summary(errors: NDArray[np.float64]) -> dict[str, Any]:
    return {
        "frames": int(errors.size),
        "median_m": float(np.median(errors)) if errors.size else None,
        "p90_m": float(np.quantile(errors, 0.9)) if errors.size else None,
    }


def observed_at_reference(
    reference: ReferenceClip,
    track: Sequence[TimedBall] | None,
) -> BallSamples:
    if track is None:
        return ball_samples(reference.observations)
    return sample_ball(track, reference.times)


def _on_window(ball: BallSamples, frame: NDArray[np.intp]) -> BallSamples:
    return BallSamples(
        ball.positions[frame], ball.observed[frame], ball.available[frame]
    )


def _stage_group(
    group: Sequence[tuple[ClipEvidence, StageMeasurements, BallSamples]],
    window: int,
    *,
    annotation: bool,
) -> dict[str, Any]:
    masked = [
        (
            measurement,
            ball,
            clip.arrays["windows"][window] & (clip.arrays["donor"] >= 0),
        )
        for clip, measurement, ball in group
    ]
    stage = np.concatenate(
        [measurement.missing_stage[mask] for measurement, _, mask in masked]
    )
    errors = np.concatenate(
        [measurement.position_error_m[mask] for measurement, _, mask in masked]
    )
    comparable = [
        (measurement, ball, mask & measurement.comparable)
        for measurement, ball, mask in masked
    ]
    errors = error_summary(errors[np.isfinite(errors)])
    loss = {key.name.lower(): int((stage == key).sum()) for key in STAGES}
    count = sum(int(mask.sum()) for _, _, mask in comparable)
    observed = sum(int((ball.observed & mask).sum()) for _, ball, mask in comparable)
    if observed + sum(loss.values()) != count:
        raise ValueError(
            "3D observations and stage losses do not partition the C9 scope"
        )
    return {
        "comparable_frames": count,
        "candidate_pair_frames": None
        if annotation
        else sum(
            int((measurement.candidate_pair & mask).sum())
            for measurement, _, mask in comparable
        ),
        "accepted_pair_frames": None
        if annotation
        else sum(
            int((measurement.accepted_pair & mask).sum())
            for measurement, _, mask in comparable
        ),
        "observed_3d_frames_comparable": observed,
        "loss_frames": loss,
        "observed_3d_with_reference": errors["frames"],
        "median_error_m": errors["median_m"],
        "p90_error_m": errors["p90_m"],
    }


def measure_condition(
    name: str,
    evidence: Sequence[ClipEvidence],
    track: Sequence[TimedBall] | None,
) -> dict[str, Any]:
    results = []
    for item in evidence:
        arrays = item.arrays
        frame = arrays["frame"]
        reference = _on_window(ball_samples(item.clip.observations), frame)
        actual = _on_window(observed_at_reference(item.clip, track), frame)
        available = (arrays["xy_reference_source"] != ReferenceSource.UNAVAILABLE) & (
            arrays["donor"] >= 0
        )
        accepted = np.zeros_like(available) if track is None else item.accepted[name]
        measured = measure_stages(
            reference, actual, available, arrays["candidate"], accepted
        )
        if not np.array_equal(measured.comparable, arrays["comparable"]):
            raise ValueError("Condition changed the C9 comparison population")
        if name == "baseline" and (
            not np.array_equal(actual.observed, arrays["observed_3d"])
            or not np.array_equal(measured.missing_stage, arrays["missing_stage"])
            or not np.array_equal(
                measured.position_error_m, arrays["position_error_m"], equal_nan=True
            )
        ):
            raise ValueError(
                f"{item.clip.observations.clip_id}: current 3D evidence differs from C9"
            )
        results.append((item, measured, actual))
    return {
        split: {
            name: _stage_group(
                [
                    item
                    for item in results
                    if split == "train_val" or item[0].clip.split == split
                ],
                index,
                annotation=track is None,
            )
            for index, name in enumerate(SCOPES)
        }
        for split in SPLITS
    }


def save_evidence(
    root: Path,
    clips: Sequence[ClipEvidence],
    c9: Mapping[str, Any],
) -> dict[str, str]:
    root.mkdir()
    pins = {}
    for item in clips:
        key = item.clip.observations.clip_id
        path = root / f"{key.rsplit('/', 1)[-1]}.npz"
        np.savez_compressed(
            path,
            frame=item.arrays["frame"],
            source_sha256=c9["clip_evidence"][key]["sha256"],
            view_loss=item.views,
            pair_loss=item.frames,
            accepted=np.stack(list(item.accepted.values())),
        )
        pins[key] = dual_sha256(path)
    return pins

"""Trace the C7 detector ball through the preregistered train/val windows."""

from __future__ import annotations

import argparse
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import numpy as np
import replay_inputs
from numpy.typing import NDArray
from replay_inputs import (
    DATASET_ID,
    REFERENCE_PINS,
    V5_PIN,
    VIDEO_ID,
    ReferenceClip,
    ball_samples,
    checked_json,
    load_reference_clips,
    load_track,
    require_pin,
)
from src.tennis_scene.evaluation.ball3d.stages import (
    MissingStage,
    ReferenceSource,
    StageMeasurements,
    match_view,
    measure_stages,
    reference_views,
    source_radius_px,
)

from src.tennis_scene.analytics.point_outcome.inputs import _read_assembly
from src.tennis_scene.clip_studio.timeline import ExportFrameGrid
from src.tennis_scene.evaluation.ball3d.coverage import (
    BallSamples,
    FrameInterval,
    match_donor_frames,
    sample_ball,
    span_coverage,
    summarize_span_coverage,
)
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.orchestration.clip_inputs import prepare_video_inputs
from src.tennis_scene.pipeline.storage.codec import unpack_value
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.tennis_scene.unsegmented.ball import (
    _executed_descriptor,
    load_alignment,
    load_detector_points,
    read_ball_receipt,
)
from src.tennis_scene.unsegmented.media import (
    chunk_frame_spans,
    media_inputs_digest,
    read_media_binding,
)
from src.utils.checksum import dual_sha256
from src.utils.geometry.keypoints import denormalize_keypoints
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import load_json, write_json_atomic

RUN = Path(__file__).resolve().parent
KNOWLEDGE = RUN.parents[1]
C7 = RUN.parent / "run-i2992-auto-ball-coverage"
C7_SUMMARY_PIN = "913874cdb0439893e340366afb3f6b88217de625a8d95925c9f62ffd8483a2a5"
C7_FULL_PIN = "5908dacb6b2167e5d8fb104655f56e877bab3be07da8222c5030d01d6531b408"
MEIJI = Path("data/tennis_multiview/processed/meiji_4cam")
CAMERAS = ("cam0", "cam1", "cam2", "cam3")
SIZE_WH = (1920, 1080)
RADIUS_PX = source_radius_px(20.0, SIZE_WH)
EVENT_RADIUS = 3
SCOPES = (
    "union",
    "serve_to_landing",
    "serve_to_reply",
    "serve",
    "landing",
    "reply",
    "deciding_contact",
    "terminal_event",
)
STAGES = tuple(stage for stage in MissingStage if stage != MissingStage.NONE)


@dataclass(frozen=True)
class Chunk:
    source: ClipSource
    interval: FrameInterval
    store: Path
    references: dict[str, Any]


@dataclass(frozen=True)
class Clip:
    reference: ReferenceClip
    xy: NDArray[np.float64]
    xy_source: NDArray[np.uint8]
    windows: NDArray[np.bool_]
    event_counts: dict[str, int]
    donor: NDArray[np.intp]
    donor_frame: NDArray[np.intp]
    detector: BallSamples
    candidate: NDArray[np.bool_]
    accepted: NDArray[np.bool_]
    selected_near: NDArray[np.bool_]

    @property
    def key(self) -> str:
        return cast(str, self.reference.observations.clip_id)


def scope_masks(
    clip: ReferenceClip, event_frames: dict[str, int]
) -> tuple[NDArray[np.bool_], dict[str, int]]:
    frames = clip.observations.frames
    windows = np.zeros((len(SCOPES), frames), bool)
    counts = {key: 0 for key in SCOPES[1:]}

    def add(scope: str, start: int, stop: int) -> None:
        windows[SCOPES.index(scope), start:stop] = True
        counts[scope] += 1

    def around(scope: str, frame: int) -> None:
        add(scope, max(0, frame - EVENT_RADIUS), min(frames, frame + EVENT_RADIUS + 1))

    for span in clip.serve_spans:
        if span.landing is not None:
            add("serve_to_landing", span.start, span.landing + 1)
            around("landing", span.landing)
        if span.reply is not None:
            add("serve_to_reply", span.start, span.reply + 1)
            around("reply", span.reply)
    for frame in clip.serve_frames:
        if frame is not None:
            around("serve", frame)
    for scope, event_id in (
        ("deciding_contact", clip.truth.deciding_contact_event_id),
        ("terminal_event", clip.truth.terminal_event_id),
    ):
        if event_id is not None:
            around(scope, event_frames[event_id])
    windows[0] = windows[1:].any(axis=0)
    return windows, counts


def reference_2d(
    v5: Path,
    row: dict[str, Any],
    clip: ReferenceClip,
    cameras: tuple[PinholeCamera, ...],
) -> tuple[NDArray[np.float64], NDArray[np.uint8], dict[str, int]]:
    directory, index, base = _read_assembly(v5, row)
    payload = base["payload"]
    metadata = payload["metadata"]
    if (
        tuple(metadata["camera_ids"]) != CAMERAS
        or tuple(video["camera_id"] for video in index["source"]["videos"]) != CAMERAS
        or (payload["width"], payload["height"]) != SIZE_WH
        or clip.observations.assembly_sha256
        != index["artifacts"]["scene_assembly"]["sha256"]
    ):
        raise ValueError(f"{row['clip_id']}: reference camera or scene mismatch")
    uv, valid = payload.get("ball_uv"), payload.get("ball_vis")
    if uv is None and valid is None:
        pixels = np.zeros((len(CAMERAS), clip.observations.frames, 2), np.float32)
        valid = np.zeros(pixels.shape[:2], bool)
    else:
        if (
            uv is None
            or valid is None
            or metadata.get("external_ball", {}).get("positions", {}).get("schema")
            != "external_ball_positions"
        ):
            raise ValueError(
                f"{row['clip_id']}: 2D references must have external ball annotation provenance"
            )
        assembly_dir = (directory / index["artifacts"]["scene_assembly"]["path"]).parent
        uv, valid = unpack_value([uv, valid], assembly_dir, base["arrays"])
        pixels = denormalize_keypoints(uv, *SIZE_WH)
    coords, kinds = reference_views(
        pixels, valid, ball_samples(clip.observations), cameras, SIZE_WH
    )

    events = read_component_descriptor(
        directory,
        row["ball_events"]["component"],
        node="event_detection",
        source_sha256=index["source_sha256"],
    )
    frames = {
        item["source_event_id"]: item["frame"]
        for item in events["payload"]["event_evidence"]["events"]
    }
    return coords, kinds, frames


def load_chunks(source: Path, expected: dict[str, Any]) -> list[Chunk]:
    pins = expected["inputs_sha256"]
    receipt = source / "ball.json"
    require_pin(receipt, pins["ball_receipt"])
    progress = read_ball_receipt(
        receipt, video_id=VIDEO_ID, inputs_sha256=pins["media"]
    )
    dataset = source / "chunks"
    dataset_id, prepared = prepare_video_inputs(dataset, VIDEO_ID)
    binding, binding_digest = read_media_binding(dataset, dataset_id, VIDEO_ID, "chunk")
    dataset_digest = dual_sha256(dataset / "dataset.json")
    if (
        dataset_id != DATASET_ID
        or media_inputs_digest(dataset_digest, binding_digest, prepared)
        != pins["media"]
    ):
        raise ValueError("Detector proof and current media inputs differ")
    spans = chunk_frame_spans(
        [load_json(clip.inputs.manifest_path) for clip in prepared], binding
    )
    sources = {clip.media.source.clip_id: clip.media.source for clip in prepared}
    if sources.keys() != spans.keys() or sources.keys() != progress["clips"].keys():
        raise ValueError("The media and detector chunk inventories disagree")
    grid = ExportFrameGrid(binding["frame_origin_sec"], binding["recording"]["fps"])
    chunks = []
    for key, (start, stop) in spans.items():
        source_clip = sources[key]
        if (
            source_clip.camera_ids != CAMERAS
            or source_clip.size != SIZE_WH
            or source_clip.num_frames != stop - start
        ):
            raise ValueError(f"{key}: camera, size or frame axis mismatch")
        interval = FrameInterval(
            grid.origin_sec + start / grid.fps,
            grid.origin_sec + stop / grid.fps,
            grid.fps,
            stop - start,
        )
        references = {
            node: item["reference"] for node, item in progress["clips"][key].items()
        }
        chunks.append(
            Chunk(source_clip, interval, source / "chunk-ball" / key, references)
        )
    if len(chunks) != 33 or sum(chunk.interval.frames for chunk in chunks) != 116711:
        raise ValueError("Require the complete C7 media inventory")
    return chunks


def assign_rows(chunks: Sequence[Chunk], clips: Sequence[Clip]) -> None:
    for index, chunk in enumerate(chunks):
        selections = [
            (clip, np.flatnonzero((clip.donor == index) & clip.windows[0]))
            for clip in clips
        ]
        selections = [(clip, frames) for clip, frames in selections if len(frames)]
        if not selections:
            continue
        points = load_detector_points(chunk.store, chunk.source, chunk.references)
        for view, camera in enumerate(CAMERAS):
            point = points[camera]
            if (
                point.camera_id != camera
                or point.source_size_wh != SIZE_WH
                or len(point.uv_px) != chunk.interval.frames
                or point.selection.method != "current"
            ):
                raise ValueError(
                    f"{chunk.source.clip_id}/{camera}: invalid current 2D points"
                )
            node = f"ball_detection/{camera}"
            ref = chunk.references[node]
            doc = _executed_descriptor(
                chunk.store, node, chunk.source, ref, "ball_detections", 2
            )
            evidence = doc["payload"]["evidence"]
            if (
                evidence["config"]["max_candidates"] != 8
                or tuple(evidence["source_size_wh"]) != SIZE_WH
            ):
                raise ValueError(
                    f"{chunk.source.clip_id}/{camera}: invalid pre-threshold candidate evidence"
                )
            roles = (
                "candidate_uv_px",
                "candidate_cells",
                "candidate_valid",
                "heatmaps",
            )
            peaks, cells, valid, heatmaps = unpack_value(
                [evidence[key] for key in roles],
                (chunk.store / ref["path"]).parent,
                doc["arrays"],
            )
            n = chunk.interval.frames
            if (
                peaks.shape != (n, 8, 2)
                or cells.shape != peaks.shape
                or valid.shape != (n, 8)
                or heatmaps.ndim != 3
                or heatmaps.shape[0] != n
            ):
                raise ValueError(
                    f"{chunk.source.clip_id}/{camera}: evidence frame axis mismatch"
                )
            width = heatmaps.shape[2]
            for clip, frames in selections:
                local = clip.donor_frame[frames]
                observed = point.observed[local]
                accepted_rows = np.flatnonzero(observed)
                selected_cell: NDArray[np.bool_] = np.zeros((len(local), 8), bool)
                for batch_start in range(0, len(accepted_rows), 32):
                    rows = accepted_rows[batch_start : batch_start + 32]
                    chosen_frames = local[rows]
                    native = heatmaps[chosen_frames].reshape(len(rows), -1)
                    peak = native.argmax(axis=1)
                    if not np.array_equal(
                        native[np.arange(len(rows)), peak],
                        point.confidence[chosen_frames],
                    ):
                        raise ValueError(
                            f"{chunk.source.clip_id}/{camera}: argmax score disagrees with chosen detector point"
                        )
                    y, x = np.divmod(peak, width)
                    selected_cell[rows] = (
                        cells[chosen_frames] == np.column_stack((x, y))[:, None, :]
                    ).all(axis=2)
                match = match_view(
                    clip.xy[view, frames],
                    peaks[local],
                    valid[local],
                    selected_cell,
                    point.selection.before_loess_uv_px[local],
                    point.uv_px[local],
                    observed,
                    RADIUS_PX,
                )
                clip.candidate[view, frames] = match.candidate
                clip.accepted[view, frames] = match.accepted
                clip.selected_near[view, frames] = match.selected_near
        print(
            f"Verified {chunk.source.clip_id} with {sum(len(frames) for _, frames in selections)} reference frames",
            flush=True,
        )


def per_view(
    origins: NDArray[np.uint8],
    candidate: NDArray[np.bool_],
    accepted: NDArray[np.bool_],
    selected_near: NDArray[np.bool_],
) -> dict[str, int]:
    available = origins != ReferenceSource.UNAVAILABLE
    return {
        "sampled": int(origins.size),
        "annotation_2d": int(
            np.count_nonzero(origins == ReferenceSource.ANNOTATION_2D)
        ),
        "projected_3d": int(np.count_nonzero(origins == ReferenceSource.PROJECTED_3D)),
        "unavailable": int(np.count_nonzero(~available)),
        "candidate_near": int(candidate.sum()),
        "candidate_missing": int((available & ~candidate).sum()),
        "accepted_near": int(accepted.sum()),
        "acceptance_missing": int((candidate & ~accepted).sum()),
        "selected_near_without_matching_candidate": int(
            (selected_near & ~accepted).sum()
        ),
    }


def report_group(
    records: Sequence[tuple[Clip, StageMeasurements]], index: int
) -> dict[str, Any]:
    frames = sum(int(clip.windows[index].sum()) for clip, _ in records)
    windows = [clip.windows[index] & (clip.donor >= 0) for clip, _ in records]
    source = np.concatenate(
        [
            clip.xy_source[:, mask]
            for (clip, _), mask in zip(records, windows, strict=True)
        ],
        axis=1,
    )
    view_rows = [
        np.concatenate(
            [
                getattr(clip, name)[:, mask]
                for (clip, _), mask in zip(records, windows, strict=True)
            ],
            axis=1,
        )
        for name in ("candidate", "accepted", "selected_near")
    ]
    stage = np.concatenate(
        [
            result.missing_stage[mask]
            for (_, result), mask in zip(records, windows, strict=True)
        ]
    )
    errors = np.concatenate(
        [
            result.position_error_m[mask]
            for (_, result), mask in zip(records, windows, strict=True)
        ]
    )
    errors = errors[np.isfinite(errors)]
    compare = [
        result.comparable & mask
        for (_, result), mask in zip(records, windows, strict=True)
    ]
    comparable = sum(int(mask.sum()) for mask in compare)
    pair = sum(
        int((result.candidate_pair & mask).sum())
        for (_, result), mask in zip(records, compare, strict=True)
    )
    accepted_pair = sum(
        int((result.accepted_pair & mask).sum())
        for (_, result), mask in zip(records, compare, strict=True)
    )
    observed = sum(
        int((clip.detector.observed & mask).sum())
        for (clip, _), mask in zip(records, compare, strict=True)
    )
    observed_with_pair = sum(
        int((clip.detector.observed & result.accepted_pair & mask).sum())
        for (clip, result), mask in zip(records, compare, strict=True)
    )
    reference_3d = sum(
        int((ball_samples(clip.reference.observations).available & mask).sum())
        for (clip, _), mask in zip(records, windows, strict=True)
    )
    loss = {item.name.lower(): int(np.count_nonzero(stage == item)) for item in STAGES}
    if observed + sum(loss.values()) != comparable:
        raise ValueError(f"Stage losses do not partition {SCOPES[index]}")
    scope = SCOPES[index]
    return {
        "events_or_spans": sum(clip.event_counts[scope] for clip, _ in records)
        if index
        else None,
        "frames": frames,
        "unmatched_detector_frames": frames - int(stage.size),
        "missing_3d_reference": int(stage.size) - reference_3d,
        "missing_2d_reference_pair_with_3d_reference": reference_3d - comparable,
        "comparable_frames": comparable,
        "candidate_pair_frames": pair,
        "accepted_pair_frames": accepted_pair,
        "observed_3d_frames_comparable": observed,
        "observed_3d_without_accepted_pair": observed - observed_with_pair,
        "observed_3d_with_reference": int(errors.size),
        "median_error_m": float(np.median(errors)) if errors.size else None,
        "p90_error_m": float(np.quantile(errors, 0.9)) if errors.size else None,
        "loss_frames": loss,
        "views": per_view(source, *view_rows),
        "by_camera": {
            camera: per_view(source[i], *(values[i] for values in view_rows))
            for i, camera in enumerate(CAMERAS)
        },
        "by_reference_source": {
            kind.name.lower(): per_view(
                source[source == kind],
                *(values[source == kind] for values in view_rows),
            )
            for kind in ReferenceSource
        },
    }


def write_report(
    out: Path,
    clips: Sequence[Clip],
    chunks: Sequence[Chunk],
    pins: dict[str, Any],
    elapsed: float,
) -> dict[str, Any]:
    measured = [
        (
            clip,
            measure_stages(
                ball_samples(clip.reference.observations),
                clip.detector,
                (clip.xy_source != ReferenceSource.UNAVAILABLE) & (clip.donor >= 0),
                clip.candidate,
                clip.accepted,
            ),
        )
        for clip in clips
    ]
    summaries = {}
    for split in ("train", "val", "train_val"):
        selected = [
            (clip, row)
            for clip, row in measured
            if split == "train_val" or clip.reference.split == split
        ]
        summaries[split] = {
            scope: report_group(selected, index) for index, scope in enumerate(SCOPES)
        }
    losses = summaries["train_val"]["union"]["loss_frames"]
    largest = max(losses.values())
    leaders = [key for key, value in losses.items() if value == largest]
    main_cause = leaders[0] if largest and len(leaders) == 1 else None

    out.mkdir(parents=True, exist_ok=False)
    evidence_dir = out / "frames"
    evidence_dir.mkdir()
    clip_hashes = {}
    for clip, result in measured:
        path = evidence_dir / f"{clip.key.rsplit('/', 1)[1]}.npz"
        keep = clip.windows[0]
        np.savez_compressed(
            path,
            frame=np.flatnonzero(keep),
            time_sec=clip.reference.times[keep],
            donor=clip.donor[keep],
            donor_frame=clip.donor_frame[keep],
            windows=clip.windows[:, keep],
            xy_reference_px=clip.xy[:, keep],
            xy_reference_source=clip.xy_source[:, keep],
            candidate=clip.candidate[:, keep],
            accepted=clip.accepted[:, keep],
            selected_near=clip.selected_near[:, keep],
            comparable=result.comparable[keep],
            observed_3d=clip.detector.observed[keep],
            missing_stage=result.missing_stage[keep],
            position_error_m=result.position_error_m[keep],
        )
        clip_hashes[clip.key] = {
            "split": clip.reference.split,
            "sha256": dual_sha256(path),
            "unmatched_clip_frames": int((clip.donor < 0).sum()),
        }
    report = {
        "schema": "ball3d_stage_diagnosis.v1",
        "implementation_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "record_head": subprocess.check_output(
            ["git", "-C", str(RUN), "rev-parse", "HEAD"], text=True
        ).strip(),
        "input_sha256": pins,
        "radius_px": RADIUS_PX,
        "camera_order": CAMERAS,
        "window_order": SCOPES,
        "chunk_order": [chunk.source.clip_id for chunk in chunks],
        "stage_codes": {item.name.lower(): int(item) for item in MissingStage},
        "reference_source_codes": {
            item.name.lower(): int(item) for item in ReferenceSource
        },
        "clip_evidence": clip_hashes,
        "summary": summaries,
        "main_cause": main_cause,
        "compare_t32": main_cause == MissingStage.CANDIDATE_2D.name.lower(),
        "gpu_seconds": 0,
        "seconds_through_measurement": elapsed,
    }
    write_json_atomic(out / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "detector-run",
        "alignment",
        "refiner",
        "i935-checkpoint",
        "baseline-track",
        "s3-export",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(Path("outputs").resolve()):
        raise ValueError("Use a new versioned directory under outputs/")
    expected = checked_json(C7 / "train-val-summary.json", C7_SUMMARY_PIN)
    inputs = expected["inputs_sha256"]
    require_pin(Path(replay_inputs.__file__), inputs["replay_inputs"])
    require_pin(args.refiner, inputs["refiner"])
    c7_full = checked_json(C7 / "full-chunk-evidence.json", C7_FULL_PIN)
    i935_pin = c7_full["detector"]["checkpoint_sha256"]
    require_pin(args.i935_checkpoint, i935_pin)
    cameras_output = load_alignment(args.alignment, inputs["alignment"])
    if (
        cameras_output.geometry is None
        or tuple(item.camera_id for item in cameras_output.geometry.cameras) != CAMERAS
    ):
        raise ValueError(
            "The pinned calibration must cover the expected cameras in order"
        )
    cameras = cameras_output.geometry.cameras
    baseline_pin = expected["candidates"]["baseline"]["track_sha256"]
    tracks = load_track(args.baseline_track, baseline_pin)
    v5 = MEIJI / "benchmarks/multiview-v5"
    gt = MEIJI / "point_outcome_gt"
    references = load_reference_clips(
        v5,
        KNOWLEDGE / "runs/run-i2937-b2-ball-first-pilot/reference.json",
        args.s3_export,
        gt / "terminal_cause_gt.v1.json",
        gt / "observations_v1/serves.tsv",
        pilot=False,
    )
    print(
        f"Loaded the frozen train/val references ({len(references)} clips)", flush=True
    )
    v5_rows = {
        row["clip_id"]: row
        for row in checked_json(v5 / "manifest.json", V5_PIN)["clips"]
    }
    chunks = load_chunks(args.detector_run.resolve(strict=True), expected)
    intervals = [chunk.interval for chunk in chunks]
    if [track.interval for track in tracks] != intervals:
        raise ValueError(
            "C7 baseline track and detector media have different chunk clocks"
        )
    clips = []
    for reference in references:
        donor, local = match_donor_frames(intervals, reference.times)
        row = v5_rows[reference.observations.clip_id]
        xy, xy_source, events = reference_2d(v5, row, reference, cameras)
        windows, counts = scope_masks(reference, events)
        scoped_times = reference.times[windows[0]]
        if np.any(
            (scoped_times < intervals[0].start_sec)
            | (scoped_times >= intervals[-1].end_sec)
        ):
            raise ValueError(
                f"{row['clip_id']}: a diagnostic frame lies outside the C7 chunk inventory"
            )
        clips.append(
            Clip(
                reference,
                xy,
                xy_source,
                windows,
                counts,
                donor,
                local,
                sample_ball(tracks, reference.times),
                *(np.zeros(xy_source.shape, bool) for _ in range(3)),
            )
        )
    for scope, c7_name in (
        ("serve_to_landing", "landing"),
        ("serve_to_reply", "reply"),
    ):
        spans = []
        for clip in clips:
            for span in clip.reference.serve_spans:
                stop = getattr(span, c7_name)
                if stop is not None:
                    spans.append(
                        span_coverage(clip.detector.observed, span.start, stop + 1)
                    )
        target = expected["conditions"]["baseline"]["train_val"]["serve_continuity"][
            c7_name
        ]
        if summarize_span_coverage(spans) != target:
            raise ValueError(
                f"{scope}: reference and observed interval totals differ from C7"
            )
    print(
        f"Verified {len(chunks)} C7 media chunks and the reference windows", flush=True
    )
    assign_rows(chunks, clips)
    report = write_report(
        output,
        clips,
        chunks,
        {
            **REFERENCE_PINS,
            "alignment": inputs["alignment"],
            "ball_receipt": inputs["ball_receipt"],
            "baseline_track": baseline_pin,
            "c7_summary": C7_SUMMARY_PIN,
            "c7_detector_evidence": C7_FULL_PIN,
            "c7_replay_inputs": inputs["replay_inputs"],
            "media": inputs["media"],
            "i935_checkpoint": i935_pin,
            "refiner": inputs["refiner"],
            "preregistration": dual_sha256(RUN / "evaluation-plan.md"),
            "diagnosis_script": dual_sha256(Path(__file__)),
        },
        perf_counter() - start,
    )
    print(
        f"Wrote {output / 'report.json'} with dominant loss {report['main_cause']}",
        flush=True,
    )


if __name__ == "__main__":
    main()

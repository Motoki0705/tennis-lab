"""Render the teacher reading as deterministic, split-isolated video QA."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from src.tasks.event_vlm.camera_layout import describe_camera_layout, sample_cameras
from src.tennis_scene.analytics.facts.contracts import FactLedger
from src.tennis_scene.analytics.facts.readings import (
    AdoptedFact,
    AdoptionBasis,
    FactReading,
    ReadingMode,
)

from .questions import QuestionKey, plan_questions
from .schema import CameraOriginSpec, FactEvidence, LedgerQaRecord, SplitName
from .video_design import DEFAULT_TOKEN_BUDGET_MAX, build_video_window_spec

if TYPE_CHECKING:
    from src.tennis_scene.analytics.facts.context import Tables

DEFAULT_CAMERAS = ("cam0", "cam1", "cam2", "cam3")


def _question_id(dataset_id: str, video_id: str, key: QuestionKey) -> str:
    payload = json.dumps((dataset_id, video_id, key), ensure_ascii=False)
    return f"{key.question_type}:{hashlib.sha256(payload.encode()).hexdigest()[:16]}"


def _variant_id(question_id: str, camera_ids: Sequence[str], layout: str) -> str:
    raw = f"{question_id}|{','.join(camera_ids)}|{layout}"
    return f"{question_id}@{hashlib.sha256(raw.encode()).hexdigest()[:8]}"


def _parse_camera_origins(
    clip: Mapping[str, Any], required_cameras: Sequence[str]
) -> dict[str, CameraOriginSpec]:
    meta = clip.get("metadata_json") or {}
    raw_origins = meta.get("camera_origins")
    if not isinstance(raw_origins, list) or not raw_origins:
        raise ValueError(
            f"Clip {clip.get('clip_id')} is missing metadata_json.camera_origins"
        )
    origins: dict[str, CameraOriginSpec] = {}
    for entry in raw_origins:
        spec = CameraOriginSpec(
            camera_id=str(entry["camera_id"]),
            offset_sec=float(entry["offset_sec"]),
            source_fps=float(entry["source_fps"]),
            source_frame_start=int(entry["source_frame_start"]),
            source_frame_end=int(entry["source_frame_end"]),
        )
        origins[spec.camera_id] = spec
    missing = [cam for cam in required_cameras if cam not in origins]
    if missing:
        raise ValueError(
            f"Clip {clip.get('clip_id')} missing camera_origins for: {missing}"
        )
    return origins


def _verify_split_and_physical_isolation(
    clips: Sequence[Mapping[str, Any]],
    points: Sequence[Mapping[str, Any]],
    ledger: FactLedger,
    origins_by_clip: Mapping[int, Mapping[str, CameraOriginSpec]],
) -> None:
    """Reject cross-split match_point_keys, overlapping global intervals, and physical frame overlaps."""
    seen_point_splits: dict[str, set[str]] = defaultdict(set)
    split_by_clip = {clip["id"]: clip["split"] for clip in clips}
    for point in points:
        if point["match_point_key"]:
            seen_point_splits[point["match_point_key"]].add(
                split_by_clip[point["clip_id"]]
            )
    for fact in ledger.records:
        subject = fact.subject
        if subject.split != split_by_clip[subject.clip_db_id]:
            raise ValueError(f"Ledger split disagrees with clip {subject.clip_id}")
        if subject.match_point_key is not None:
            seen_point_splits[subject.match_point_key].add(subject.split)

    leaked = {
        key: sorted(splits)
        for key, splits in seen_point_splits.items()
        if len(splits) > 1
    }
    if leaked:
        raise ValueError(f"Cross-split match_point_key leak detected: {leaked}")

    ordered = sorted(clips, key=lambda c: float(c["global_start_sec"]))
    for prev, curr in zip(ordered, ordered[1:], strict=False):
        if float(curr["global_start_sec"]) < float(prev["global_end_sec"]) - 1e-6:
            raise ValueError(
                f"Overlapping clip intervals: {prev['clip_id']} "
                f"({prev['global_start_sec']}..{prev['global_end_sec']}) vs "
                f"{curr['clip_id']} ({curr['global_start_sec']}..{curr['global_end_sec']})"
            )

    # Verify per-camera physical frame ranges do not overlap across any clips (incl. test).
    spans_by_cam: dict[str, list[tuple[int, int, str, str]]] = defaultdict(list)
    for clip in ordered:
        cid = int(clip["id"])
        for cam, origin in origins_by_clip[cid].items():
            spans_by_cam[cam].append(
                (
                    origin.source_frame_start,
                    origin.source_frame_end,
                    str(clip["clip_id"]),
                    str(clip["split"]),
                )
            )
    for cam, spans in spans_by_cam.items():
        spans.sort(key=lambda s: (s[0], s[1]))
        for prev_s, curr_s in zip(spans, spans[1:], strict=False):
            if curr_s[0] <= prev_s[1]:
                raise ValueError(
                    f"Overlapping physical frames on {cam}: "
                    f"{prev_s[2]} ({prev_s[3]}, {prev_s[0]}..{prev_s[1]}) vs "
                    f"{curr_s[2]} ({curr_s[3]}, {curr_s[0]}..{curr_s[1]})"
                )


def select_gt_release(
    tables: Tables, gt_release_sha256: str | None
) -> tuple[int | None, str | None]:
    releases = list(tables.get("point_outcome_gt_releases", ()))
    if gt_release_sha256 is not None:
        releases = [row for row in releases if row["gt_sha256"] == gt_release_sha256]
        if len(releases) != 1:
            raise ValueError(
                "Expected one outcome GT release with the requested SHA-256"
            )
    if len(releases) > 1:
        raise ValueError("Select one outcome GT release with --gt-release-sha256")
    if not releases:
        return None, None
    [release] = releases
    return int(release["id"]), str(release["gt_sha256"])


def _evidence(fact: AdoptedFact) -> FactEvidence:
    original = fact.original
    basis = fact.admission.adoption_basis
    if basis not in (AdoptionBasis.CONFIRMED, AdoptionBasis.POLICY_RELAX):
        raise ValueError(f"Fact {original.id} was not admitted as a teacher")
    return FactEvidence(
        record_id=original.id,
        kind=original.kind,
        adoption_basis=basis,
        source=original.prediction.source
        if original.prediction is not None
        else original.source,
    )


def generate_db_qa_records(
    tables: Tables,
    ledger: FactLedger,
    reading: FactReading,
    *,
    snapshot_sha256: str,
    allowed_splits: Sequence[SplitName] = ("train", "val"),
    camera_seed: int = 3668,
    min_cameras: int = 2,
    max_cameras: int = 4,
    available_cameras: Sequence[str] = DEFAULT_CAMERAS,
    token_budget_max: int = DEFAULT_TOKEN_BUDGET_MAX,
    gt_release_sha256: str | None = None,
    media_sha256_by_camera: Mapping[str, str] | None = None,
) -> tuple[list[LedgerQaRecord], str | None]:
    """Create train/val QA from a scoped fact snapshot and its teacher reading."""
    if reading.mode != ReadingMode.TEACHER or reading.scope != ledger.scope:
        raise ValueError("QA generation requires the scoped teacher reading")
    if not set(allowed_splits) <= {"train", "val"}:
        raise ValueError(
            "Forbidden split for QA generation (test is strictly prohibited)"
        )
    [ingest] = tables["ingest_runs"]
    if (
        ingest["id"] != ledger.scope.ingest_run_id
        or ingest["owner_team_id"] != ledger.scope.owner_team_id
    ):
        raise ValueError("Ingest metadata differs from the ledger scope")
    clips = {clip["id"]: clip for clip in tables["clips"]}
    if not clips or {clip["match_context_id"] for clip in clips.values()} != {
        ledger.scope.match_context_id
    }:
        raise ValueError("QA requires clips from a single scoped match context")
    origins = {
        key: _parse_camera_origins(clip, available_cameras)
        for key, clip in clips.items()
    }
    ordered = sorted(clips.values(), key=lambda clip: clip["global_start_sec"])
    _verify_split_and_physical_isolation(ordered, tables["points"], ledger, origins)
    next_clips = {
        prev["id"]: nxt for prev, nxt in zip(ordered, ordered[1:], strict=False)
    }
    gt_release_id, gt_sha = select_gt_release(tables, gt_release_sha256)
    plan = plan_questions(
        tables, ledger, reading, gt_release_id, allowed_splits=allowed_splits
    )
    dataset_id, video_id = ingest["dataset_id"], ingest["video_id"]
    records = []
    for draft in plan.questions:
        clip = clips[draft.clip_db_id]
        next_clip = next_clips.get(clip["id"])
        question_id = _question_id(dataset_id, video_id, draft.key)
        cameras, layout = sample_cameras(
            available_cameras,
            key=question_id,
            seed=camera_seed,
            min_cameras=min_cameras,
            max_cameras=max_cameras,
        )
        next_starts = (
            {
                camera: spec.source_frame_start
                for camera, spec in origins[next_clip["id"]].items()
            }
            if next_clip is not None
            else {}
        )
        window = build_video_window_spec(
            clip_id=clip["clip_id"],
            clip_global_start_sec=clip["global_start_sec"],
            clip_num_frames=clip["num_frames"],
            fps=clip["fps"],
            desired_start_frame=draft.start,
            desired_stop_frame=draft.stop,
            next_clip_global_start_sec=next_clip["global_start_sec"]
            if next_clip is not None
            else None,
            question_type=draft.key.question_type,
            camera_ids=cameras,
            camera_origins=origins[clip["id"]],
            next_clip_camera_starts=next_starts,
            layout=layout,
            dense_intervals=draft.dense,
            anchor_frames=draft.target_frames,
            token_budget_max=token_budget_max,
        )
        records.append(
            LedgerQaRecord(
                question_id=question_id,
                variant_id=_variant_id(question_id, cameras, layout),
                question_type=draft.key.question_type,
                split=clip["split"],
                dataset_id=dataset_id,
                video_id=video_id,
                clip_id=clip["clip_id"],
                match_point_key=draft.key.match_point_key,
                target_frames=draft.target_frames,
                anchor_events=draft.key.anchor_events,
                question=f"{draft.body} {describe_camera_layout(cameras, layout)}",
                answer=draft.answer,
                window=window,
                evidence=tuple(_evidence(fact) for fact in draft.facts),
                snapshot_sha256=snapshot_sha256,
                # Map the snapshot column to the field in the persisted QA contract.
                v4_manifest_sha256=ingest["match_manifest_sha256"],
                gt_release_sha256=gt_sha,
                media_sha256=(
                    {camera: media_sha256_by_camera[camera] for camera in cameras}
                    if media_sha256_by_camera is not None
                    else {}
                ),
            )
        )
    if len({record.question_id for record in records}) != len(records):
        raise ValueError("Duplicate question IDs in the scoped dataset")
    return sorted(
        records, key=lambda r: (r.split, r.clip_id, r.question_type, r.question_id)
    ), gt_sha

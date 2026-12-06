"""Deterministic 12-type video QA generator grounded in an analytics DB snapshot."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.tasks.event_vlm.camera_layout import describe_camera_layout, sample_cameras
from src.tennis_scene.ball_event_labels import (
    EVENT_CLASSES_V4,
    EVENT_SUBTYPES_BY_KIND_V4,
    EVENT_SUBTYPES_V4,
)

from .schema import (
    RULE_VERSION,
    AnswerSpec,
    DbQaQuestionType,
    DbQaRecord,
    EvidenceRef,
    ProvenanceTier,
    SplitName,
)
from .video_design import (
    DEFAULT_TOKEN_BUDGET_MAX,
    VIDEO_DESIGN_BY_QUESTION_TYPE,
    build_video_window_spec,
)

DEFAULT_CAMERAS: tuple[str, ...] = ("cam0", "cam1", "cam2", "cam3")
FIXED_BOUNCE_WINDOW_BEFORE_S = 0.25
FIXED_BOUNCE_WINDOW_AFTER_S = 0.75
FIXED_BOUNCE_BOUNDARY_MARGIN_S = 0.125
NET_SPLIT_EQUAL_MARGIN_S = 0.125
DURATION_TOLERANCE_S = 0.125

_CONTACT_LABELS_PROMPT = ". ".join(
    f"{kind} allows " + ", ".join(EVENT_SUBTYPES_V4[idx] for idx in indices)
    for kind, indices in zip(EVENT_CLASSES_V4, EVENT_SUBTYPES_BY_KIND_V4, strict=True)
)

_SHOT_KINDS = frozenset({"serve", "shot"})


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _question_id(
    dataset_id: str,
    video_id: str,
    match_point_key: str,
    question_type: DbQaQuestionType,
    anchor_key: str,
    window_key: str,
) -> str:
    raw = "|".join(
        (dataset_id, video_id, match_point_key, question_type, anchor_key, window_key)
    )
    return f"{question_type}:{_sha256_text(raw)[:16]}"


def _variant_id(question_id: str, camera_ids: Sequence[str], layout: str) -> str:
    raw = f"{question_id}|{','.join(camera_ids)}|{layout}"
    return f"{question_id}@{_sha256_text(raw)[:8]}"


def _tier_from_tags(tags: Sequence[str]) -> ProvenanceTier:
    tag_set = set(tags)
    uncertain_markers = {
        "event_status:probable",
        "event_status:uncertain",
        "gt_source:ai_draft",
        "gt_confidence:low",
    }
    if tag_set & uncertain_markers:
        return "tier3_uncertain"
    derived_markers = {
        "table:shot_hitter_estimates",
        "table:player_identity_maps",
        "table:player_position_samples",
        "table:shot_geometry_features",
        "table:net_plane_crossings",
        "table:point_outcome_gt_serve_attempts",
    }
    if tag_set & derived_markers:
        return "tier2_derived"
    return "tier1_direct"


def _duration_bucket(seconds: float) -> str:
    if seconds < 0.5:
        return "lt_0.5s"
    if seconds < 1.0:
        return "0.5_to_1.0s"
    if seconds < 1.5:
        return "1.0_to_1.5s"
    return "ge_1.5s"


def _verify_split_isolation(
    clips: Sequence[Mapping[str, Any]],
    points_by_clip: Mapping[int, Mapping[str, Any]],
) -> None:
    """Reject duplicate/cross-split match_point_keys and overlapping clip intervals."""
    seen_point_splits: dict[str, set[str]] = defaultdict(set)
    for clip in clips:
        split = str(clip["split"])
        point = points_by_clip.get(int(clip["id"]))
        if point is not None and point.get("match_point_key"):
            seen_point_splits[str(point["match_point_key"])].add(split)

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


def _resolve_global_player(
    identity_rows: Sequence[Mapping[str, Any]],
    local_player_id: int,
    frame: int,
) -> tuple[str, int] | None:
    for row in identity_rows:
        if row.get("resolution_status") != "resolved":
            continue
        if row.get("global_player_id") is None:
            continue
        if int(row["local_player_id"]) != local_player_id:
            continue
        if int(row["start_frame"]) <= frame < int(row["end_frame"]):
            return str(row["global_player_id"]), int(row["id"])
    return None


def generate_db_qa_records(
    snapshot: Mapping[str, Any],
    *,
    snapshot_sha256: str,
    allowed_splits: Sequence[SplitName] = ("train", "val"),
    camera_seed: int = 3668,
    min_cameras: int = 2,
    max_cameras: int = 4,
    available_cameras: Sequence[str] = DEFAULT_CAMERAS,
    token_budget_max: int = DEFAULT_TOKEN_BUDGET_MAX,
) -> list[DbQaRecord]:
    """Generate deterministic 12-type video QA records from a DB snapshot."""
    for split in allowed_splits:
        if split not in ("train", "val"):
            raise ValueError(
                f"Forbidden split for QA generation (test is strictly prohibited): {split!r}"
            )
    allowed_split_set = set(allowed_splits)

    ingest_runs = snapshot.get("ingest_runs", [])
    if not ingest_runs:
        raise ValueError("Snapshot contains no ingest_runs")
    ingest = ingest_runs[0]
    dataset_id = str(ingest["dataset_id"])
    video_id = str(ingest["video_id"])
    v4_manifest_sha256 = str(ingest["v4_manifest_sha256"])

    clips = list(snapshot.get("clips", []))
    points_by_clip: dict[int, Mapping[str, Any]] = {
        int(p["clip_id"]): p for p in snapshot.get("points", [])
    }
    _verify_split_isolation(clips, points_by_clip)

    ordered_clips = sorted(clips, key=lambda c: float(c["global_start_sec"]))
    next_clip_start_by_id: dict[int, float | None] = {}
    for idx, clip in enumerate(ordered_clips):
        nxt = ordered_clips[idx + 1] if idx + 1 < len(ordered_clips) else None
        next_clip_start_by_id[int(clip["id"])] = (
            float(nxt["global_start_sec"]) if nxt is not None else None
        )

    events_by_clip: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    event_by_id: dict[int, Mapping[str, Any]] = {}
    for ev in snapshot.get("ball_events", []):
        events_by_clip[int(ev["clip_id"])].append(ev)
        event_by_id[int(ev["id"])] = ev
    for ev_list in events_by_clip.values():
        ev_list.sort(key=lambda e: (int(e["frame"]), int(e["id"])))

    hitter_by_event: dict[int, Mapping[str, Any]] = {
        int(h["ball_event_id"]): h for h in snapshot.get("shot_hitter_estimates", [])
    }
    geom_by_event: dict[int, Mapping[str, Any]] = {
        int(g["ball_event_id"]): g for g in snapshot.get("shot_geometry_features", [])
    }
    primary_crossing_by_event: dict[int, Mapping[str, Any]] = {}
    for cr in snapshot.get("net_plane_crossings", []):
        if cr.get("is_primary") and cr.get("status") == "crossed":
            primary_crossing_by_event[int(cr["ball_event_id"])] = cr

    identities_by_clip: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in snapshot.get("player_identity_maps", []):
        identities_by_clip[int(row["clip_id"])].append(row)

    pos_by_event: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for pos in snapshot.get("player_position_samples", []):
        if pos.get("event_id") is not None and pos.get("phase") in (
            "shot_contact",
            "serve_contact",
        ):
            pos_by_event[int(pos["event_id"])].append(pos)

    gt_label_by_clip: dict[int, Mapping[str, Any]] = {
        int(g["clip_id"]): g for g in snapshot.get("point_outcome_gt_labels", [])
    }
    gt_serves_by_clip: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for sa in snapshot.get("point_outcome_gt_serve_attempts", []):
        gt_serves_by_clip[int(sa["clip_id"])].append(sa)
    for sa_list in gt_serves_by_clip.values():
        sa_list.sort(key=lambda s: (int(s["attempt_index"]), int(s["id"])))

    records: list[DbQaRecord] = []

    for clip in ordered_clips:
        raw_split = str(clip["split"])
        if raw_split == "test" or raw_split not in allowed_split_set:
            continue
        clip_split: SplitName = "train" if raw_split == "train" else "val"
        clip_db_id = int(clip["id"])
        clip_id = str(clip["clip_id"])
        fps = float(clip["fps"])
        num_frames = int(clip["num_frames"])
        clip_start_sec = float(clip["global_start_sec"])
        next_start_sec = next_clip_start_by_id[clip_db_id]

        point = points_by_clip.get(clip_db_id)
        if point is None or not point.get("match_point_key"):
            continue
        match_point_key = str(point["match_point_key"])

        clip_events = events_by_clip[clip_db_id]
        adopted_in_point = [
            ev
            for ev in clip_events
            if ev.get("adopted_in_v4") is True
            and ev.get("in_point") is True
            and ev.get("status") in ("certain", "probable", "uncertain")
            and ev.get("kind") is not None
            and ev.get("subtype") is not None
        ]
        shots_in_point = [ev for ev in adopted_in_point if ev["kind"] in _SHOT_KINDS]

        def _emit(
            *,
            qtype: DbQaQuestionType,
            anchor_key: str,
            target_frames: Sequence[int],
            desired_start_frame: int,
            desired_stop_frame: int,
            dense_intervals: Sequence[tuple[int, int]],
            question_body: str,
            answer: AnswerSpec,
            evidence: Sequence[EvidenceRef],
            tags: Sequence[str],
            _split: SplitName = clip_split,
            _clip_id: str = clip_id,
            _match_point_key: str = match_point_key,
            _clip_start_sec: float = clip_start_sec,
            _num_frames: int = num_frames,
            _fps: float = fps,
            _next_start_sec: float | None = next_start_sec,
        ) -> None:
            win_key = f"{max(0, desired_start_frame)}:{desired_stop_frame}"
            qid = _question_id(
                dataset_id, video_id, _match_point_key, qtype, anchor_key, win_key
            )
            cams, layout = sample_cameras(
                available_cameras,
                key=qid,
                seed=camera_seed,
                min_cameras=min_cameras,
                max_cameras=max_cameras,
            )
            window = build_video_window_spec(
                clip_id=_clip_id,
                clip_global_start_sec=_clip_start_sec,
                clip_num_frames=_num_frames,
                fps=_fps,
                desired_start_frame=desired_start_frame,
                desired_stop_frame=desired_stop_frame,
                next_clip_global_start_sec=_next_start_sec,
                question_type=qtype,
                camera_ids=cams,
                layout=layout,
                dense_intervals=dense_intervals,
                anchor_frames=target_frames,
                token_budget_max=token_budget_max,
            )
            full_question = f"{question_body} {describe_camera_layout(cams, layout)}"
            ordered_tags = tuple(sorted(set(tags)))
            records.append(
                DbQaRecord(
                    question_id=qid,
                    variant_id=_variant_id(qid, cams, layout),
                    question_type=qtype,
                    split=_split,
                    dataset_id=dataset_id,
                    video_id=video_id,
                    clip_id=_clip_id,
                    match_point_key=_match_point_key,
                    target_frames=tuple(target_frames),
                    question=full_question,
                    answer=answer,
                    window=window,
                    evidence=tuple(evidence),
                    provenance_tier=_tier_from_tags(ordered_tags),
                    provenance_tags=ordered_tags,
                    snapshot_sha256=snapshot_sha256,
                    v4_manifest_sha256=v4_manifest_sha256,
                    rule_version=RULE_VERSION,
                )
            )

        # 1. contact_classification
        for ev in adopted_in_point:
            frame = int(ev["frame"])
            ev_id = int(ev["id"])
            status_tag = f"event_status:{ev['status']}"
            start_f = frame - int(round(1.0 * fps))
            stop_f = frame + int(round(1.0 * fps)) + 1
            rel_s = (frame - max(0, start_f)) / fps
            kind, subtype = str(ev["kind"]), str(ev["subtype"])
            _emit(
                qtype="contact_classification",
                anchor_key=f"ev:{ev['source_event_id']}",
                target_frames=(frame,),
                desired_start_frame=start_f,
                desired_stop_frame=stop_f,
                dense_intervals=(),
                question_body=(
                    f"Classify the contact in this soft tennis clip at {rel_s:.3f} s "
                    f"from the first displayed frame. {_CONTACT_LABELS_PROMPT}. "
                    "Return JSON with status, kind, and subtype."
                ),
                answer=AnswerSpec(
                    answer_type="contact_a1",
                    value={"status": "resolved", "kind": kind, "subtype": subtype},
                    answer_bucket=f"{kind}/{subtype}",
                ),
                evidence=(
                    EvidenceRef(
                        table="ball_events",
                        row_id=ev_id,
                        role="target_contact",
                        provenance=status_tag,
                    ),
                ),
                tags=("table:ball_events", status_tag),
            )

        # 2. same_player_pair_comparison (consecutive same-side shots; reset on serve)
        last_by_side: dict[int, tuple[Mapping[str, Any], str, int, int]] = {}
        for ev in shots_in_point:
            if ev["kind"] == "serve":
                last_by_side.clear()
            side = ev.get("court_side")
            if side is None:
                continue
            side_int = int(side)
            ev_id = int(ev["id"])
            frame = int(ev["frame"])
            hitter = hitter_by_event.get(ev_id)
            if (
                hitter is None
                or hitter.get("resolution_status") != "resolved"
                or hitter.get("local_player_id") is None
            ):
                last_by_side.pop(side_int, None)
                continue
            resolved_id = _resolve_global_player(
                identities_by_clip[clip_db_id], int(hitter["local_player_id"]), frame
            )
            if resolved_id is None:
                last_by_side.pop(side_int, None)
                continue
            gid, map_row_id = resolved_id
            prev_entry = last_by_side.get(side_int)
            if prev_entry is not None:
                prev_ev, prev_gid, prev_hitter_id, prev_map_id = prev_entry
                f1, f2 = int(prev_ev["frame"]), frame
                if f2 > f1:
                    start_f = f1 - int(round(0.5 * fps))
                    stop_f = f2 + int(round(0.5 * fps)) + 1
                    t1 = (f1 - max(0, start_f)) / fps
                    t2 = (f2 - max(0, start_f)) / fps
                    ans = "same_player" if gid == prev_gid else "partner"
                    _emit(
                        qtype="same_player_pair_comparison",
                        anchor_key=f"pair:{prev_ev['source_event_id']}_{ev['source_event_id']}",
                        target_frames=(f1, f2),
                        desired_start_frame=start_f,
                        desired_stop_frame=stop_f,
                        dense_intervals=(
                            (f1 - int(round(0.5 * fps)), f1 + int(round(0.5 * fps))),
                            (f2 - int(round(0.5 * fps)), f2 + int(round(0.5 * fps))),
                        ),
                        question_body=(
                            f"Consider the two marked same-side shots at {t1:.3f} s and "
                            f"{t2:.3f} s from the start of this clip. Were they hit by "
                            "the same player or by their doubles partner? "
                            "Answer with same_player or partner."
                        ),
                        answer=AnswerSpec(
                            answer_type="enum",
                            value=ans,
                            answer_bucket=ans,
                            allowed_values=("same_player", "partner"),
                        ),
                        evidence=(
                            EvidenceRef(
                                table="ball_events",
                                row_id=int(prev_ev["id"]),
                                role="shot_1",
                                provenance=f"event_status:{prev_ev['status']}",
                            ),
                            EvidenceRef(
                                table="ball_events",
                                row_id=ev_id,
                                role="shot_2",
                                provenance=f"event_status:{ev['status']}",
                            ),
                            EvidenceRef(
                                table="shot_hitter_estimates",
                                row_id=prev_hitter_id,
                                role="hitter_1",
                                provenance="resolved",
                            ),
                            EvidenceRef(
                                table="shot_hitter_estimates",
                                row_id=int(hitter["id"]),
                                role="hitter_2",
                                provenance="resolved",
                            ),
                            EvidenceRef(
                                table="player_identity_maps",
                                row_id=prev_map_id,
                                role="identity_1",
                                provenance="resolved",
                            ),
                            EvidenceRef(
                                table="player_identity_maps",
                                row_id=map_row_id,
                                role="identity_2",
                                provenance="resolved",
                            ),
                        ),
                        tags=(
                            "table:ball_events",
                            "table:shot_hitter_estimates",
                            "table:player_identity_maps",
                            f"event_status:{prev_ev['status']}",
                            f"event_status:{ev['status']}",
                        ),
                    )
            last_by_side[side_int] = (ev, gid, int(hitter["id"]), map_row_id)

        # 3. net_zone_player_count
        for ev in shots_in_point:
            ev_id = int(ev["id"])
            frame = int(ev["frame"])
            samples = pos_by_event.get(ev_id, [])
            if len(samples) != 4 or any(s.get("zone") is None for s in samples):
                continue
            net_count = sum(1 for s in samples if s["zone"] == "net_to_service_line")
            start_f = frame - int(round(0.5 * fps))
            stop_f = frame + int(round(0.5 * fps)) + 1
            rel_s = (frame - max(0, start_f)) / fps
            _emit(
                qtype="net_zone_player_count",
                anchor_key=f"netzone:{ev['source_event_id']}",
                target_frames=(frame,),
                desired_start_frame=start_f,
                desired_stop_frame=stop_f,
                dense_intervals=(),
                question_body=(
                    f"At the shot contact at {rel_s:.3f} s from the start of this clip, "
                    "how many players in total are positioned between the net and the "
                    "service lines? Answer with an integer."
                ),
                answer=AnswerSpec(
                    answer_type="integer",
                    value=net_count,
                    answer_bucket=str(net_count),
                ),
                evidence=(
                    EvidenceRef(
                        table="ball_events",
                        row_id=ev_id,
                        role="shot",
                        provenance=f"event_status:{ev['status']}",
                    ),
                    *(
                        EvidenceRef(
                            table="player_position_samples",
                            row_id=int(s["id"]),
                            role=f"player_slot_{s['slot']}",
                            provenance=f"zone:{s['zone']}",
                        )
                        for s in samples
                    ),
                ),
                tags=(
                    "table:ball_events",
                    "table:player_position_samples",
                    f"event_status:{ev['status']}",
                ),
            )

        # 4, 5, 6, 7, 8: Geometry-backed shot QA
        for ev in shots_in_point:
            ev_id = int(ev["id"])
            frame = int(ev["frame"])
            geom = geom_by_event.get(ev_id)
            if geom is None:
                continue
            geom_id = int(geom["id"])
            status_tag = f"event_status:{ev['status']}"
            bounce_f = (
                int(geom["first_bounce_frame"])
                if geom.get("first_bounce_frame") is not None
                else None
            )
            bounce_t = (
                float(geom["first_bounce_time_s"])
                if geom.get("first_bounce_time_s") is not None
                else None
            )
            contact_t = (
                float(geom["contact_time_s"])
                if geom.get("contact_time_s") is not None
                else float(ev["time_s"])
            )
            landing_observed = geom.get("landing_source_kind") == "observed"

            # 4. shot_course
            course = geom.get("landing_course")
            if course in ("crosscourt", "down_the_line"):
                end_ref = bounce_f if bounce_f is not None else frame + int(round(1.5 * fps))
                start_f = frame - int(round(0.3 * fps))
                stop_f = max(frame + 1, end_ref + int(round(0.3 * fps)) + 1)
                rel_s = (frame - max(0, start_f)) / fps
                _emit(
                    qtype="shot_course",
                    anchor_key=f"course:{ev['source_event_id']}",
                    target_frames=(frame,),
                    desired_start_frame=start_f,
                    desired_stop_frame=stop_f,
                    dense_intervals=(),
                    question_body=(
                        f"Is the shot hit at {rel_s:.3f} s crosscourt or down_the_line? "
                        "Answer with crosscourt or down_the_line."
                    ),
                    answer=AnswerSpec(
                        answer_type="enum",
                        value=str(course),
                        answer_bucket=str(course),
                        allowed_values=("crosscourt", "down_the_line"),
                    ),
                    evidence=(
                        EvidenceRef(
                            table="ball_events",
                            row_id=ev_id,
                            role="shot",
                            provenance=status_tag,
                        ),
                        EvidenceRef(
                            table="shot_geometry_features",
                            row_id=geom_id,
                            role="landing_course",
                            provenance=f"landing_source:{geom.get('landing_source_kind')}",
                        ),
                    ),
                    tags=("table:ball_events", "table:shot_geometry_features", status_tag),
                )

            # 5. landing_line_call
            landing_result = geom.get("landing_result")
            if (
                landing_observed
                and bounce_f is not None
                and landing_result in ("in", "out_long", "out_wide")
            ):
                start_f = frame - int(round(0.2 * fps))
                stop_f = bounce_f + int(round(0.5 * fps)) + 1
                rel_s = (frame - max(0, start_f)) / fps
                _emit(
                    qtype="landing_line_call",
                    anchor_key=f"landing:{ev['source_event_id']}",
                    target_frames=(frame, bounce_f),
                    desired_start_frame=start_f,
                    desired_stop_frame=stop_f,
                    dense_intervals=(
                        (bounce_f - int(round(0.35 * fps)), bounce_f + int(round(0.35 * fps))),
                    ),
                    question_body=(
                        f"For the shot hit at {rel_s:.3f} s, is its first landing in, "
                        "out_long, or out_wide? Answer with in, out_long, or out_wide."
                    ),
                    answer=AnswerSpec(
                        answer_type="enum",
                        value=str(landing_result),
                        answer_bucket=str(landing_result),
                        allowed_values=("in", "out_long", "out_wide"),
                    ),
                    evidence=(
                        EvidenceRef(
                            table="ball_events",
                            row_id=ev_id,
                            role="shot",
                            provenance=status_tag,
                        ),
                        EvidenceRef(
                            table="shot_geometry_features",
                            row_id=geom_id,
                            role="landing_result",
                            provenance="landing_source:observed",
                        ),
                    ),
                    tags=("table:ball_events", "table:shot_geometry_features", status_tag),
                )

            # 6. shot_to_bounce_duration
            if landing_observed and bounce_f is not None and bounce_t is not None:
                dt = bounce_t - contact_t
                if dt > 0.0:
                    start_f = frame - int(round(0.3 * fps))
                    stop_f = bounce_f + int(round(0.3 * fps)) + 1
                    rel_s = (frame - max(0, start_f)) / fps
                    _emit(
                        qtype="shot_to_bounce_duration",
                        anchor_key=f"dur:{ev['source_event_id']}",
                        target_frames=(frame, bounce_f),
                        desired_start_frame=start_f,
                        desired_stop_frame=stop_f,
                        dense_intervals=(),
                        question_body=(
                            f"How many seconds elapse from the shot contact at {rel_s:.3f} s "
                            "to its first bounce? Answer in seconds as a decimal number."
                        ),
                        answer=AnswerSpec(
                            answer_type="seconds",
                            value=round(dt, 3),
                            answer_bucket=_duration_bucket(dt),
                            unit="s",
                            tolerance=DURATION_TOLERANCE_S,
                        ),
                        evidence=(
                            EvidenceRef(
                                table="ball_events",
                                row_id=ev_id,
                                role="shot",
                                provenance=status_tag,
                            ),
                            EvidenceRef(
                                table="shot_geometry_features",
                                row_id=geom_id,
                                role="first_bounce",
                                provenance="landing_source:observed",
                            ),
                        ),
                        tags=("table:ball_events", "table:shot_geometry_features", status_tag),
                    )

            # 7. net_split_time_comparison
            crossing = primary_crossing_by_event.get(ev_id)
            if (
                landing_observed
                and bounce_f is not None
                and bounce_t is not None
                and crossing is not None
                and crossing.get("time_s") is not None
            ):
                cross_t = float(crossing["time_s"])
                dt1 = cross_t - contact_t
                dt2 = bounce_t - cross_t
                if dt1 > 0.0 and dt2 > 0.0:
                    if abs(dt1 - dt2) <= NET_SPLIT_EQUAL_MARGIN_S:
                        split_ans = "nearly_equal"
                    elif dt1 > dt2:
                        split_ans = "first_half_longer"
                    else:
                        split_ans = "second_half_longer"
                    start_f = frame - int(round(0.2 * fps))
                    stop_f = bounce_f + int(round(0.3 * fps)) + 1
                    rel_s = (frame - max(0, start_f)) / fps
                    _emit(
                        qtype="net_split_time_comparison",
                        anchor_key=f"netsplit:{ev['source_event_id']}",
                        target_frames=(frame, bounce_f),
                        desired_start_frame=start_f,
                        desired_stop_frame=stop_f,
                        dense_intervals=(),
                        question_body=(
                            f"For the shot at {rel_s:.3f} s, compare the travel time from "
                            "contact to the net plane versus from the net plane to the first "
                            "bounce. Answer with first_half_longer, second_half_longer, "
                            "or nearly_equal."
                        ),
                        answer=AnswerSpec(
                            answer_type="enum",
                            value=split_ans,
                            answer_bucket=split_ans,
                            allowed_values=(
                                "first_half_longer",
                                "second_half_longer",
                                "nearly_equal",
                            ),
                        ),
                        evidence=(
                            EvidenceRef(
                                table="ball_events",
                                row_id=ev_id,
                                role="shot",
                                provenance=status_tag,
                            ),
                            EvidenceRef(
                                table="shot_geometry_features",
                                row_id=geom_id,
                                role="first_bounce",
                                provenance="landing_source:observed",
                            ),
                            EvidenceRef(
                                table="net_plane_crossings",
                                row_id=int(crossing["id"]),
                                role="primary_net_crossing",
                                provenance="status:crossed",
                            ),
                        ),
                        tags=(
                            "table:ball_events",
                            "table:shot_geometry_features",
                            "table:net_plane_crossings",
                            status_tag,
                        ),
                    )

            # 8. bounce_within_fixed_window
            if landing_observed and bounce_f is not None and bounce_t is not None:
                dt = bounce_t - contact_t
                if abs(dt - FIXED_BOUNCE_WINDOW_AFTER_S) > FIXED_BOUNCE_BOUNDARY_MARGIN_S:
                    in_win = dt < FIXED_BOUNCE_WINDOW_AFTER_S
                    ans = "inside_window" if in_win else "after_window"
                    start_f = frame - int(round(FIXED_BOUNCE_WINDOW_BEFORE_S * fps))
                    stop_f = frame + int(round(FIXED_BOUNCE_WINDOW_AFTER_S * fps)) + 1
                    rel_s = (frame - max(0, start_f)) / fps
                    _emit(
                        qtype="bounce_within_fixed_window",
                        anchor_key=f"fixedwin:{ev['source_event_id']}",
                        target_frames=(frame,),
                        desired_start_frame=start_f,
                        desired_stop_frame=stop_f,
                        dense_intervals=(),
                        question_body=(
                            f"For the shot hit at {rel_s:.3f} s, does its first bounce "
                            "occur within this displayed clip window or after the window "
                            "ends? Answer with inside_window or after_window."
                        ),
                        answer=AnswerSpec(
                            answer_type="enum",
                            value=ans,
                            answer_bucket=ans,
                            allowed_values=("inside_window", "after_window"),
                        ),
                        evidence=(
                            EvidenceRef(
                                table="ball_events",
                                row_id=ev_id,
                                role="shot",
                                provenance=status_tag,
                            ),
                            EvidenceRef(
                                table="shot_geometry_features",
                                row_id=geom_id,
                                role="first_bounce",
                                provenance="landing_source:observed",
                            ),
                        ),
                        tags=("table:ball_events", "table:shot_geometry_features", status_tag),
                    )

        # 9. interval_shot_count (point-level shot count including serve)
        if len(shots_in_point) >= 2:
            first_f = int(shots_in_point[0]["frame"])
            last_f = int(shots_in_point[-1]["frame"])
            start_f = max(0, first_f - int(round(0.5 * fps)))
            stop_f = min(num_frames, last_f + int(round(0.5 * fps)) + 1)
            shot_count = len(shots_in_point)
            _emit(
                qtype="interval_shot_count",
                anchor_key=f"count:{match_point_key}",
                target_frames=(first_f, last_f),
                desired_start_frame=start_f,
                desired_stop_frame=stop_f,
                dense_intervals=(),
                question_body=(
                    "How many shots (including serves) are hit during this marked "
                    "rally interval? Answer with an integer."
                ),
                answer=AnswerSpec(
                    answer_type="integer",
                    value=shot_count,
                    answer_bucket=f"{shot_count}_shots",
                ),
                evidence=tuple(
                    EvidenceRef(
                        table="ball_events",
                        row_id=int(s["id"]),
                        role=f"shot_{idx + 1}",
                        provenance=f"event_status:{s['status']}",
                    )
                    for idx, s in enumerate(shots_in_point)
                ),
                tags=(
                    "table:ball_events",
                    *(f"event_status:{s['status']}" for s in shots_in_point),
                ),
            )

        # 10. serve_result
        for sa in gt_serves_by_clip[clip_db_id]:
            result = sa.get("result")
            if result not in ("in", "fault", "let"):
                continue
            serve_ev_id = sa.get("ball_event_id")
            if serve_ev_id is None or int(serve_ev_id) not in event_by_id:
                continue
            serve_ev = event_by_id[int(serve_ev_id)]
            serve_f = int(serve_ev["frame"])
            evidence_end_f = serve_f + int(round(2.0 * fps))
            for ev in adopted_in_point:
                if int(ev["frame"]) > serve_f:
                    evidence_end_f = max(evidence_end_f, int(ev["frame"]))
                    if ev["kind"] in _SHOT_KINDS:
                        break
            start_f = serve_f - int(round(0.5 * fps))
            stop_f = min(num_frames, evidence_end_f + int(round(1.0 * fps)) + 1)
            rel_s = (serve_f - max(0, start_f)) / fps
            _emit(
                qtype="serve_result",
                anchor_key=f"serve:{serve_ev['source_event_id']}:{sa['attempt_index']}",
                target_frames=(serve_f,),
                desired_start_frame=start_f,
                desired_stop_frame=stop_f,
                dense_intervals=((serve_f, min(stop_f - 1, evidence_end_f)),),
                question_body=(
                    f"What is the outcome of the serve hit at {rel_s:.3f} s? "
                    "Answer with in, fault, or let."
                ),
                answer=AnswerSpec(
                    answer_type="enum",
                    value=str(result),
                    answer_bucket=str(result),
                    allowed_values=("in", "fault", "let"),
                ),
                evidence=(
                    EvidenceRef(
                        table="ball_events",
                        row_id=int(serve_ev["id"]),
                        role="serve_contact",
                        provenance=f"event_status:{serve_ev['status']}",
                    ),
                    EvidenceRef(
                        table="point_outcome_gt_serve_attempts",
                        row_id=int(sa["id"]),
                        role="serve_result",
                        provenance=f"basis:{sa.get('result_basis')}",
                    ),
                ),
                tags=(
                    "table:ball_events",
                    "table:point_outcome_gt_serve_attempts",
                    f"event_status:{serve_ev['status']}",
                ),
            )

        # 11. point_terminal_cause & 12. point_winner_side
        gt_label = gt_label_by_clip.get(clip_db_id)
        if gt_label is not None:
            gt_id = int(gt_label["id"])
            gt_source = str(gt_label.get("label_source_kind") or "unknown")
            gt_conf = str(gt_label.get("confidence") or "unknown")
            term_frame = (
                int(gt_label["terminal_frame"])
                if gt_label.get("terminal_frame") is not None
                else num_frames - 1
            )
            deciding_ev_id = gt_label.get("deciding_contact_event_id")
            deciding_f = (
                int(event_by_id[int(deciding_ev_id)]["frame"])
                if deciding_ev_id is not None and int(deciding_ev_id) in event_by_id
                else max(0, term_frame - int(round(1.5 * fps)))
            )

            # 11. point_terminal_cause
            term_cause = gt_label.get("terminal_cause")
            if term_cause in (
                "net_error",
                "out_long",
                "out_wide",
                "unreturned",
                "double_fault",
            ):
                design_11 = VIDEO_DESIGN_BY_QUESTION_TYPE["point_terminal_cause"]
                start_f = max(0, deciding_f - int(round(1.5 * fps)))
                stop_f = term_frame + int(round(design_11.post_terminal_reaction_sec * fps)) + 1
                _emit(
                    qtype="point_terminal_cause",
                    anchor_key=f"cause:{match_point_key}",
                    target_frames=(deciding_f, term_frame),
                    desired_start_frame=start_f,
                    desired_stop_frame=stop_f,
                    dense_intervals=((deciding_f, term_frame + int(round(0.5 * fps))),),
                    question_body=(
                        "How did this point end? Answer with net_error, out_long, "
                        "out_wide, unreturned, or double_fault."
                    ),
                    answer=AnswerSpec(
                        answer_type="enum",
                        value=str(term_cause),
                        answer_bucket=str(term_cause),
                        allowed_values=(
                            "net_error",
                            "out_long",
                            "out_wide",
                            "unreturned",
                            "double_fault",
                        ),
                    ),
                    evidence=(
                        EvidenceRef(
                            table="point_outcome_gt_labels",
                            row_id=gt_id,
                            role="terminal_cause",
                            provenance=f"{gt_source}:{gt_conf}",
                        ),
                    ),
                    tags=(
                        "table:point_outcome_gt_labels",
                        f"gt_source:{gt_source}",
                        f"gt_confidence:{gt_conf}",
                    ),
                )

            # 12. point_winner_side (includes post-point reaction window)
            winner_team = gt_label.get("winner_team")
            server_team = point.get("server_team")
            if winner_team in ("A", "B") and server_team in ("A", "B"):
                winner_side_ans = (
                    "serving_side" if winner_team == server_team else "receiving_side"
                )
                design_12 = VIDEO_DESIGN_BY_QUESTION_TYPE["point_winner_side"]
                start_f = 0
                stop_f = term_frame + int(round(design_12.post_terminal_reaction_sec * fps)) + 1
                first_serve_f = (
                    int(shots_in_point[0]["frame"]) if shots_in_point else 0
                )
                _emit(
                    qtype="point_winner_side",
                    anchor_key=f"winner:{match_point_key}",
                    target_frames=(first_serve_f, term_frame),
                    desired_start_frame=start_f,
                    desired_stop_frame=stop_f,
                    dense_intervals=(
                        (start_f, min(num_frames - 1, first_serve_f + int(round(1.5 * fps)))),
                        (deciding_f, term_frame + int(round(1.0 * fps))),
                        (
                            term_frame + int(round(1.0 * fps)),
                            term_frame + int(round(design_12.post_terminal_reaction_sec * fps)),
                        ),
                    ),
                    question_body=(
                        "Which side won this point, the serving_side or the "
                        "receiving_side? Consider the rally outcome and post-point "
                        "player reactions. Answer with serving_side or receiving_side."
                    ),
                    answer=AnswerSpec(
                        answer_type="enum",
                        value=winner_side_ans,
                        answer_bucket=winner_side_ans,
                        allowed_values=("serving_side", "receiving_side"),
                    ),
                    evidence=(
                        EvidenceRef(
                            table="points",
                            row_id=int(point["id"]),
                            role="server_team",
                            provenance=f"score_status:{point.get('score_status')}",
                        ),
                        EvidenceRef(
                            table="point_outcome_gt_labels",
                            row_id=gt_id,
                            role="winner_team",
                            provenance=f"{gt_source}:{gt_conf}",
                        ),
                    ),
                    tags=(
                        "table:points",
                        "table:point_outcome_gt_labels",
                        f"gt_source:{gt_source}",
                        f"gt_confidence:{gt_conf}",
                    ),
                )

    records.sort(key=lambda r: (r.split, r.clip_id, r.question_type, r.question_id))
    return records


def load_snapshot(path: Path) -> tuple[dict[str, Any], str]:
    """Read a deterministic analytics DB JSON snapshot and compute its SHA-256."""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    data: dict[str, Any] = json.loads(raw.decode("utf-8"))
    return data, digest

"""Unit tests for analytics-DB video QA generation, sync decoding, guards, SFT bridge, and scoring."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import av
import numpy as np
import pytest
import torch

from src.tasks.event_vlm.db_qa import (
    ALL_QUESTION_TYPES,
    build_synthetic_video_payloads,
    decode_raw_video_payloads,
    encode_db_qa_for_sft,
    format_assistant_answer,
    generate_db_qa_records,
    sample_balanced_rounds,
    score_answer,
    score_predictions,
    sha256_file_stream,
)
from src.tasks.event_vlm.db_qa.__main__ import main
from src.tasks.event_vlm.db_qa.schema import DbQaQuestionType, LedgerQaRecord
from src.tasks.event_vlm.db_qa.snapshot import SNAPSHOT_VERSION
from src.tasks.event_vlm.serving.registry import Registry
from src.tasks.event_vlm.sft.adapters import ModelAdapter, pack_chats
from src.tasks.event_vlm.vlm_inputs import TokenCounts
from src.tennis_scene.analytics.facts.contracts import (
    Candidate,
    Chain,
    Decision,
    FactKind,
    FactLedger,
    FactRecord,
    Scope,
)
from src.tennis_scene.analytics.facts.policy import (
    FactPolicy,
    PolicyDecision,
    group_key,
)
from src.tennis_scene.analytics.facts.qa_exclusions import qa_exclusion_reasons
from src.tennis_scene.analytics.facts.reader import project_facts
from src.tennis_scene.analytics.facts.readings import (
    AdoptionBasis,
    ReadingMode,
    read_view,
)
from src.tennis_scene.analytics.geometry import LEGACY_BIN_VERSION

_FAKE_SHA = "a" * 64
_GT_SHA_V1 = "c" * 64
_GT_SHA_V2 = "d" * 64


def _camera_origins(
    base_start: int, num_frames: int, fps: float = 60.0
) -> list[dict[str, Any]]:
    """Build per-camera origins with distinct non-zero offsets and physical frame spans."""
    offsets = {"cam0": 0.0, "cam1": 1.0, "cam2": 2.0, "cam3": 3.0}
    return [
        {
            "camera_id": cam,
            "offset_sec": off,
            "source_fps": fps,
            "source_frame_start": base_start + int(off * fps),
            "source_frame_end": base_start + int(off * fps) + num_frames - 1,
        }
        for cam, off in offsets.items()
    ]


def _minimal_snapshot() -> dict[str, Any]:
    """Synthetic snapshot using detailed event vocabulary (kind='shot', subtype='serve_overhead')."""
    fps = 60.0
    return {
        "ingest_runs": [
            {
                "id": 1,
                "dataset_id": "meiji_4cam",
                "video_id": "video_000",
                "match_manifest_sha256": "b" * 64,
            }
        ],
        "clips": [
            {
                "id": 10,
                "clip_id": "video_000/clip_000",
                "split": "train",
                "global_start_sec": 10.0,
                "global_end_sec": 16.0,
                "fps": fps,
                "num_frames": 360,
                "metadata_json": {
                    "camera_origins": _camera_origins(600, 360, fps),
                    "unlabelable_intervals": [],
                },
            },
            {
                "id": 20,
                "clip_id": "video_000/clip_001",
                "split": "val",
                "global_start_sec": 26.0,
                "global_end_sec": 32.0,
                "fps": fps,
                "num_frames": 360,
                "metadata_json": {
                    "camera_origins": _camera_origins(1560, 360, fps),
                    "unlabelable_intervals": [],
                },
            },
            {
                "id": 30,
                "clip_id": "video_000/clip_002",
                "split": "test",
                "global_start_sec": 35.0,
                "global_end_sec": 41.0,
                "fps": fps,
                "num_frames": 360,
                "metadata_json": {
                    "camera_origins": _camera_origins(2100, 360, fps),
                    "unlabelable_intervals": [],
                },
            },
        ],
        "points": [
            {
                "id": 100,
                "clip_id": 10,
                "match_point_key": "m0:p000",
                "server_team": "A",
                "score_status": "confirmed",
            },
            {
                "id": 200,
                "clip_id": 20,
                "match_point_key": "m0:p001",
                "server_team": "B",
                "score_status": "confirmed",
            },
            {
                "id": 300,
                "clip_id": 30,
                "match_point_key": "m0:p002",
                "server_team": "A",
                "score_status": "confirmed",
            },
        ],
        "ball_events": [
            # Clip 10: 1st serve fault (e000) -> 2nd serve in (e001) -> bounce (e002) -> return (e003) -> shot2 (e004)
            {
                "id": 1000,
                "clip_id": 10,
                "source_event_id": "e000",
                "frame": 20,
                "time_s": 20 / fps,
                "kind": "shot",
                "subtype": "serve_overhead",
                "status": "certain",
                "court_side": 1,
                "adopted": True,
                "in_point": True,
            },
            {
                "id": 1001,
                "clip_id": 10,
                "source_event_id": "e001",
                "frame": 60,
                "time_s": 1.0,
                "kind": "shot",
                "subtype": "serve_overhead",
                "status": "certain",
                "court_side": 1,
                "adopted": True,
                "in_point": True,
            },
            {
                "id": 1002,
                "clip_id": 10,
                "source_event_id": "e002",
                "frame": 90,
                "time_s": 1.5,
                "kind": "bounce",
                "subtype": "bounce",
                "status": "certain",
                "court_side": -1,
                "adopted": True,
                "in_point": True,
            },
            {
                "id": 1003,
                "clip_id": 10,
                "source_event_id": "e003",
                "frame": 120,
                "time_s": 2.0,
                "kind": "shot",
                "subtype": "groundstroke_forehand",
                "status": "certain",
                "court_side": -1,
                "adopted": True,
                "in_point": True,
            },
            {
                "id": 1004,
                "clip_id": 10,
                "source_event_id": "e004",
                "frame": 180,
                "time_s": 3.0,
                "kind": "shot",
                "subtype": "groundstroke_backhand",
                "status": "certain",
                "court_side": 1,
                "adopted": True,
                "in_point": True,
            },
            # Excluded event: must never be emitted
            {
                "id": 1005,
                "clip_id": 10,
                "source_event_id": "e005",
                "frame": 200,
                "time_s": 3.333,
                "kind": "shot",
                "subtype": "smash",
                "status": None,
                "court_side": 1,
                "adopted": False,
                "in_point": False,
            },
            # Clip 20 (val): one serve
            {
                "id": 2001,
                "clip_id": 20,
                "source_event_id": "e001",
                "frame": 60,
                "time_s": 1.0,
                "kind": "shot",
                "subtype": "serve_overhead",
                "status": "certain",
                "court_side": 1,
                "adopted": True,
                "in_point": True,
            },
            # Clip 30 (test): must never be emitted
            {
                "id": 3001,
                "clip_id": 30,
                "source_event_id": "e001",
                "frame": 60,
                "time_s": 1.0,
                "kind": "shot",
                "subtype": "serve_overhead",
                "status": "certain",
                "court_side": 1,
                "adopted": True,
                "in_point": True,
            },
        ],
        "shot_hitter_estimates": [
            {
                "id": 500,
                "ball_event_id": 1000,
                "resolution_status": "resolved",
                "local_player_id": 1,
            },
            {
                "id": 501,
                "ball_event_id": 1001,
                "resolution_status": "resolved",
                "local_player_id": 1,
            },
            {
                "id": 502,
                "ball_event_id": 1004,
                "resolution_status": "resolved",
                "local_player_id": 2,
            },
        ],
        "player_identity_maps": [
            {
                "id": 601,
                "clip_id": 10,
                "local_player_id": 1,
                "global_player_id": "P1",
                "start_frame": 0,
                "end_frame": 360,
                "resolution_status": "resolved",
            },
            {
                "id": 602,
                "clip_id": 10,
                "local_player_id": 2,
                "global_player_id": "P2",
                "start_frame": 0,
                "end_frame": 360,
                "resolution_status": "resolved",
            },
        ],
        "player_position_samples": [
            {
                "id": 701,
                "clip_id": 10,
                "event_id": 1001,
                "phase": "serve_contact",
                "slot": 0,
                "zone": "behind_baseline",
            },
            {
                "id": 702,
                "clip_id": 10,
                "event_id": 1001,
                "phase": "serve_contact",
                "slot": 1,
                "zone": "net_to_service_line",
            },
            {
                "id": 703,
                "clip_id": 10,
                "event_id": 1001,
                "phase": "serve_contact",
                "slot": 2,
                "zone": "net_to_service_line",
            },
            {
                "id": 704,
                "clip_id": 10,
                "event_id": 1001,
                "phase": "serve_contact",
                "slot": 3,
                "zone": "behind_baseline",
            },
        ],
        "shot_geometry_features": [
            {
                "id": 801,
                "clip_id": 10,
                "ball_event_id": 1001,
                "contact_time_s": 1.0,
                "first_bounce_frame": 90,
                "first_bounce_time_s": 1.5,
                "landing_course": "crosscourt",
                "landing_result": "in",
                "landing_source_kind": "observed",
            },
            {
                "id": 802,
                "clip_id": 10,
                "ball_event_id": 1003,
                "contact_time_s": 2.0,
                "first_bounce_frame": 160,
                "first_bounce_time_s": 2.667,
                "landing_course": None,
                "landing_result": "uncertain",
                "landing_source_kind": "estimated",
            },
        ],
        "net_plane_crossings": [
            {
                "id": 901,
                "clip_id": 10,
                "ball_event_id": 1001,
                "is_primary": True,
                "status": "crossed",
                "time_s": 1.24,
            }
        ],
        "point_outcome_gt_releases": [{"id": 1, "gt_sha256": _GT_SHA_V1}],
        "point_outcome_gt_labels": [
            {
                "id": 1201,
                "release_id": 1,
                "clip_id": 10,
                "terminal_cause": "net_error",
                "deciding_contact_event_id": 1004,
                "terminal_frame": 330,
                "winner_team": "B",
                "winner_consistency": "consistent",
                "undetermined_reason": None,
                "confidence": "high",
                "label_source_kind": "human_reviewed",
            },
            {
                "id": 1202,
                "release_id": 1,
                "clip_id": 20,
                "terminal_cause": "out_long",
                "deciding_contact_event_id": 2001,
                "terminal_frame": 330,
                "winner_team": "B",
                "winner_consistency": "consistent",
                "undetermined_reason": None,
                "confidence": "low",
                "label_source_kind": "ai_draft",
            },
        ],
        "point_outcome_gt_serve_attempts": [
            {
                "id": 1101,
                "label_id": 1201,
                "clip_id": 10,
                "ball_event_id": 1001,
                "attempt_index": 1,
                "result": "in",
                "result_basis": "returned_after_bounce",
            },
            {
                "id": 1102,
                "label_id": 1201,
                "clip_id": 10,
                "ball_event_id": 1000,
                "attempt_index": 0,
                "result": "unknown",
                "result_basis": "unknown",
            },
            {
                "id": 1103,
                "label_id": 1202,
                "clip_id": 20,
                "ball_event_id": 2001,
                "attempt_index": 0,
                "result": "in",
                "result_basis": "returned_after_bounce",
            },
        ],
    }


_SCOPE = Scope(1, 1, 1)


def _project(snapshot: dict[str, Any]) -> FactLedger:
    [ingest] = snapshot["ingest_runs"]
    ingest.update(
        owner_team_id=1,
        definition_version="v1",
        projects_json_sha256=None,
        derived_inputs_sha256=None,
        summary_json={"input_mode": "gt"},
    )
    clips = {row["id"]: row for row in snapshot["clips"]}
    points = {row["clip_id"]: row for row in snapshot["points"]}
    events = {row["id"]: row for row in snapshot["ball_events"]}
    for clip in clips.values():
        clip["match_context_id"] = 1
    for point in points.values():
        point.update(
            start_frame=0,
            end_frame=330,
            evidence_json={},
            terminal_cause="unknown",
            terminal_cause_source="unknown",
            score_source="projects_json",
            outcome_prediction_id=None,
            winner_team=None,
            score_before_json=None,
            score_after_json=None,
        )
    for event in events.values():
        event.update(
            event_source="annotation",
            event_stream_id=event["clip_id"],
            statistical_eligible=True,
            point_id=points[event["clip_id"]]["id"],
        )
    for hitter in snapshot["shot_hitter_estimates"]:
        hitter.update(
            evidence_json={"source": "rule"},
            candidates_json=[],
            rejection_reason=None,
            rule_version="v1",
            local_player_index=0,
        )
    for identity in snapshot["player_identity_maps"]:
        identity.update(mapping_version="v1", evidence_json={"source": "auto_link"})
    for pos in snapshot["player_position_samples"]:
        pos["frame"] = events[pos["event_id"]]["frame"]
        pos.setdefault("input_sha256", _FAKE_SHA)
        pos.setdefault("zone_missing_reason", None)
    for shot in snapshot["shot_geometry_features"]:
        shot.update(
            line_margin_m=None,
            landing_missing_reason=None,
            quality_json={},
            profile_id=1,
            definition_version="s4_geometry.v4",
            bin_version=LEGACY_BIN_VERSION,
            bins_json={"landing_course": shot.get("landing_course")},
        )
    for crossing in snapshot["net_plane_crossings"]:
        crossing["source_kind"] = "observed"
    for label in snapshot["point_outcome_gt_labels"]:
        label.update(
            match_point_key=points[label["clip_id"]]["match_point_key"],
            point_id=points[label["clip_id"]]["id"],
            evidence_json={},
            terminal_event_id=None,
        )
    for attempt in snapshot["point_outcome_gt_serve_attempts"]:
        attempt.update(serve_number=1, replay_index=0, result_evidence_json={})
    snapshot.setdefault(
        "event_streams",
        [
            {
                "id": clip["id"],
                "clip_id": clip["id"],
                "producer": "annotation",
                "coverage": [[0, clip["num_frames"]]],
            }
            for clip in clips.values()
        ],
    )
    ledger: FactLedger = project_facts(snapshot, _SCOPE)
    return ledger


def _policy(
    ledger: FactLedger,
    decisions: dict[tuple[str, str, str | None], PolicyDecision | None] | None = None,
) -> FactPolicy:
    return FactPolicy(
        _FAKE_SHA, {}, {"ingest": ledger.input_configuration}, decisions or {}
    )


def _generate(
    snapshot: dict[str, Any],
    *,
    ledger: FactLedger | None = None,
    policy: FactPolicy | None = None,
    **kwargs: Any,
) -> tuple[list[LedgerQaRecord], str | None]:
    if ledger is None:
        ledger = _project(snapshot)
    result: tuple[list[LedgerQaRecord], str | None] = generate_db_qa_records(
        snapshot,
        ledger,
        read_view(ledger, ReadingMode.TEACHER, policy or _policy(ledger)),
        **kwargs,
    )
    return result


def test_generate_all_12_types_annotated_serve_reset_and_unlabelable_guard() -> None:
    snap = _minimal_snapshot()
    recs_a, gt_sha = _generate(snap, snapshot_sha256=_FAKE_SHA, camera_seed=3668)
    recs_b, _ = _generate(snap, snapshot_sha256=_FAKE_SHA, camera_seed=3668)
    assert recs_a == recs_b
    assert gt_sha == _GT_SHA_V1

    train_qtypes = {r.question_type for r in recs_a if r.split == "train"}
    assert train_qtypes == set(ALL_QUESTION_TYPES)
    assert all(r.split in ("train", "val") for r in recs_a)
    assert all(r.clip_id != "video_000/clip_002" for r in recs_a)

    # Major 5: serve_overhead reset prevents pairing e000 (1st serve fault) with e001 (2nd serve).
    pair_recs = [r for r in recs_a if r.question_type == "same_player_pair_comparison"]
    assert len(pair_recs) == 1
    assert pair_recs[0].target_frames == (60, 180)
    assert pair_recs[0].answer.value == "partner"

    # Major 5: interval_shot_count counts only from the last serve (e001, e003, e004 -> 3 shots, not 4).
    count_recs = [r for r in recs_a if r.question_type == "interval_shot_count"]
    assert len(count_recs) == 1
    assert count_recs[0].answer.value == 3
    snap["event_streams"][0]["coverage"] = [[0, 100], [100, 360]]
    contiguous, _ = _generate(snap, snapshot_sha256=_FAKE_SHA)
    assert [
        r for r in contiguous if r.question_type == "interval_shot_count"
    ] == count_recs

    # Major 5: unlabelable_intervals overlapping the rally suppresses interval_shot_count.
    snap_gap = _minimal_snapshot()
    snap_gap["event_streams"] = [{
        "id": 10,
        "clip_id": 10,
        "producer": "annotation",
        "coverage": [[0, 100], [101, 360]],
    }]
    recs_gap, _ = _generate(snap_gap, snapshot_sha256=_FAKE_SHA)
    assert not any(r.question_type == "interval_shot_count" for r in recs_gap)


def test_position_question_counts_only_complete_adopted_inputs() -> None:
    snapshot = _minimal_snapshot()
    original = tuple(snapshot["player_position_samples"])
    alternate = [
        {**row, "id": row["id"] + 1000, "input_sha256": "e" * 64} for row in original
    ]
    alternate[0]["zone"] = None
    snapshot["player_position_samples"].extend(alternate)
    records, _ = _generate(snapshot, snapshot_sha256=_FAKE_SHA)
    [count] = [row for row in records if row.question_type == "net_zone_player_count"]
    assert count.answer.value == 2
    assert {
        ref.source.row_id
        for ref in count.evidence
        if ref.kind == FactKind.PLAYER_POSITION_ZONE
    } == {701, 702, 703, 704}

    alternate[0]["zone"] = "net_to_service_line"
    ambiguous, _ = _generate(snapshot, snapshot_sha256=_FAKE_SHA)
    assert not any(row.question_type == "net_zone_player_count" for row in ambiguous)


def test_qa_landing_exclusions_follow_the_generated_question() -> None:
    snapshot = _minimal_snapshot()
    observed, estimated = snapshot["shot_geometry_features"]
    observed.update(first_bounce_frame=105, first_bounce_time_s=1.75)
    estimated["landing_course"] = "crosscourt"
    generated, _ = _generate(snapshot, snapshot_sha256=_FAKE_SHA)
    assert not any(
        q.question_type == "shot_course" and q.target_frames[0] == 120
        for q in generated
    )
    assert any(
        q.question_type == "landing_line_call" and q.target_frames == (60, 105)
        for q in generated
    )
    assert not any(
        q.question_type == "bounce_within_fixed_window" and q.target_frames == (60,)
        for q in generated
    )
    assert not any(
        q.question_type == "landing_line_call" and q.target_frames[0] == 120
        for q in generated
    )

    ledger = _project(snapshot)
    reasons = qa_exclusion_reasons(ledger, snapshot, 1, _policy(ledger))
    assert reasons["shot_geometry_features/801/first_bounce_time_s/first_bounce"] == (
        "bounce_within_fixed_window/fixed_window_boundary_margin",
    )
    assert (
        "shot_course/landing_estimated"
        in reasons["shot_geometry_features/802/bins_json/landing_course/landing_course"]
    )


def test_major3_guard_only_caps_extension_never_trims_normal_window() -> None:
    # Next clip starts only 1.5s after clip 10 ends (16.0s vs 17.5s -> guard 15.5s < 16.0s).
    # Shot at 15.2s (frame 312) and bounce at 15.7s (frame 342) MUST stay inside the normal clip window.
    snap = _minimal_snapshot()
    snap["clips"][1]["global_start_sec"] = 17.5
    snap["clips"][1]["global_end_sec"] = 23.5
    snap["clips"][1]["metadata_json"]["camera_origins"] = _camera_origins(
        1050, 360, 60.0
    )
    snap["ball_events"].append(
        {
            "id": 1009,
            "clip_id": 10,
            "source_event_id": "e009",
            "frame": 312,
            "time_s": 5.2,
            "kind": "shot",
            "subtype": "groundstroke_forehand",
            "status": "certain",
            "court_side": 1,
            "adopted": True,
            "in_point": True,
        }
    )
    snap["shot_geometry_features"].append(
        {
            "id": 809,
            "clip_id": 10,
            "ball_event_id": 1009,
            "contact_time_s": 5.2,
            "first_bounce_frame": 342,
            "first_bounce_time_s": 5.7,
            "landing_course": "crosscourt",
            "landing_result": "in",
            "landing_source_kind": "observed",
        }
    )
    recs, _ = _generate(snap, snapshot_sha256=_FAKE_SHA)
    late_fw = next(
        r
        for r in recs
        if r.question_type == "bounce_within_fixed_window" and r.target_frames == (312,)
    )
    # Normal window is NOT trimmed to 15.5s; it runs to clip end 16.0s (frame 360), containing bounce at 342.
    assert late_fw.window.stop_frame == 358
    assert late_fw.answer.value == "inside_window"

    # Meanwhile, point_winner_side on clip 10 cannot extend beyond clip end 16.0s because next clip is 1.5s away.
    win_rec = next(
        r for r in recs if r.split == "train" and r.question_type == "point_winner_side"
    )
    assert win_rec.window.extends_beyond_clip_end is False
    assert win_rec.window.stop_frame == 360


def test_major4_gt_release_selection_label_join_and_hold_filtering() -> None:
    snap = _minimal_snapshot()
    snap["point_outcome_gt_releases"].append({"id": 2, "gt_sha256": _GT_SHA_V2})
    snap["point_outcome_gt_labels"].append(
        {
            "id": 1299,
            "release_id": 2,
            "clip_id": 10,
            "terminal_cause": "out_wide",
            "deciding_contact_event_id": 1004,
            "terminal_frame": 330,
            "winner_team": "A",
            "winner_consistency": "conflict",  # hold must exclude cause & winner
            "undetermined_reason": None,
            "confidence": "high",
            "label_source_kind": "human_reviewed",
        }
    )
    snap["point_outcome_gt_serve_attempts"].append(
        {
            "id": 1199,
            "label_id": 1299,
            "clip_id": 10,
            "ball_event_id": 1001,
            "attempt_index": 1,
            "result": "fault",
            "result_basis": "selected_visual_observation",
        }
    )

    # Multiple releases without explicit gt_release_sha256 must fail loudly.
    with pytest.raises(ValueError, match="Select one outcome GT release"):
        _generate(snap, snapshot_sha256=_FAKE_SHA)

    # Selecting V1 keeps only V1's serve attempt ('in') and ignores V2 ('fault').
    recs_v1, sha_v1 = _generate(
        snap, snapshot_sha256=_FAKE_SHA, gt_release_sha256=_GT_SHA_V1
    )
    assert sha_v1 == _GT_SHA_V1
    train_serves = [
        r for r in recs_v1 if r.split == "train" and r.question_type == "serve_result"
    ]
    assert len(train_serves) == 1 and train_serves[0].answer.value == "in"
    val_serve = next(
        r for r in recs_v1 if r.split == "val" and r.question_type == "serve_result"
    )
    assert val_serve.adoption_basis == AdoptionBasis.CONFIRMED

    # Selecting V2 applies winner_consistency='conflict' hold to exclude cause/winner on clip 10.
    recs_v2, sha_v2 = _generate(
        snap, snapshot_sha256=_FAKE_SHA, gt_release_sha256=_GT_SHA_V2
    )
    assert sha_v2 == _GT_SHA_V2
    assert not any(
        r.split == "train"
        and r.question_type in ("point_terminal_cause", "point_winner_side")
        for r in recs_v2
    )
    train_serves_v2 = [
        r for r in recs_v2 if r.split == "train" and r.question_type == "serve_result"
    ]
    assert len(train_serves_v2) == 1 and train_serves_v2[0].answer.value == "fault"


@pytest.mark.parametrize(
    ("qtype", "anchors", "kind", "row_id", "expected"),
    [
        (
            "contact_classification",
            ("e002",),
            FactKind.CONTACT_SUBTYPE,
            1002,
            {"status": "resolved", "kind": "bounce", "subtype": "bounce"},
        ),
        (
            "same_player_pair_comparison",
            ("e001", "e004"),
            FactKind.PLAYER_IDENTITY,
            602,
            "partner",
        ),
        ("net_zone_player_count", ("e001",), FactKind.PLAYER_POSITION_ZONE, 702, 2),
        ("shot_course", ("e001",), FactKind.LANDING_COURSE, 801, "crosscourt"),
        ("landing_line_call", ("e001",), FactKind.LANDING_RESULT, 801, "in"),
        ("shot_to_bounce_duration", ("e001",), FactKind.FIRST_BOUNCE, 801, 0.5),
        (
            "net_split_time_comparison",
            ("e001",),
            FactKind.NET_CROSSING_TIME,
            901,
            "nearly_equal",
        ),
        (
            "bounce_within_fixed_window",
            ("e001",),
            FactKind.FIRST_BOUNCE,
            801,
            "inside_window",
        ),
        ("interval_shot_count", (), FactKind.CONTACT_SUBTYPE, 1001, 3),
        ("serve_result", ("e001",), FactKind.SERVE_RESULT, 1101, "in"),
        ("point_terminal_cause", (), FactKind.TERMINAL_CAUSE, 1201, "net_error"),
        ("point_winner_side", (), FactKind.POINT_WINNER, 1201, "receiving_side"),
    ],
)
def test_each_question_uses_only_admitted_facts(
    qtype: DbQaQuestionType,
    anchors: tuple[str, ...],
    kind: FactKind,
    row_id: int,
    expected: Any,
) -> None:
    tables = _minimal_snapshot()
    if qtype == "interval_shot_count":
        tables["ball_events"][0]["in_point"] = False
    ledger = _project(tables)
    [target] = [
        r for r in ledger.records if r.kind == kind and r.source.row_id == row_id
    ]

    def matching(
        edited: FactRecord, outcome: PolicyDecision | None
    ) -> list[LedgerQaRecord]:
        updated = replace(
            ledger,
            records=tuple(edited if r.id == target.id else r for r in ledger.records),
        )
        decisions = (
            {group_key(edited): outcome} if edited.decision == Decision.HELD else {}
        )
        records, _ = _generate(
            tables,
            ledger=updated,
            policy=_policy(updated, decisions),
            snapshot_sha256=_FAKE_SHA,
        )
        return [
            record
            for record in records
            if record.split == "train"
            and record.question_type == qtype
            and record.anchor_events == anchors
        ]

    [confirmed] = matching(target, None)
    assert confirmed.answer.value == expected
    assert confirmed.adoption_basis == AdoptionBasis.CONFIRMED
    assert target.id in {ref.record_id for ref in confirmed.evidence}
    predicted = Candidate(
        target.value, replace(target.source, field="saved_prediction")
    )
    held = replace(
        target,
        decision=Decision.HELD,
        value=None,
        prediction=predicted,
        candidates=(predicted,),
        hold_reason="review_pending",
        hold_origin_missing_reason="source_evidence_unavailable",
        chain=Chain.ROOT,
    )
    [relaxed] = matching(held, PolicyDecision.RELAX)
    assert relaxed.answer.value == expected
    assert relaxed.adoption_basis == AdoptionBasis.POLICY_RELAX
    [evidence] = [ref for ref in relaxed.evidence if ref.record_id == target.id]
    assert evidence.source == predicted.source
    for excluded_decision in (None, PolicyDecision.ESTIMATE, PolicyDecision.REJECT):
        assert matching(held, excluded_decision) == []
    outside = replace(
        target,
        decision=Decision.NOT_APPLICABLE,
        value=None,
        exclusion_reason="outside_point",
        candidates=(),
    )
    assert matching(outside, None) == []


def test_split_isolation_checks_test_metadata() -> None:
    snapshot = _minimal_snapshot()
    with pytest.raises(ValueError, match="Forbidden split"):
        _generate(snapshot, snapshot_sha256=_FAKE_SHA, allowed_splits=("test",))
    snapshot["points"][-1]["match_point_key"] = snapshot["points"][0]["match_point_key"]
    with pytest.raises(ValueError, match="Cross-split match_point_key"):
        _generate(snapshot, snapshot_sha256=_FAKE_SHA)
    snapshot["points"][-1]["match_point_key"] = "held-out-point"
    snapshot["clips"][-1]["metadata_json"]["camera_origins"] = _camera_origins(
        1800, 360
    )
    with pytest.raises(ValueError, match="Overlapping physical frames"):
        _generate(snapshot, snapshot_sha256=_FAKE_SHA)


def test_cli_reads_scoped_snapshot_and_policy(tmp_path: Path) -> None:
    snapshot = _minimal_snapshot()
    ledger = _project(snapshot)
    path = tmp_path / "snapshot.json"
    policy_folder = tmp_path / "policy"
    policy_folder.mkdir()
    policy = policy_folder / "policy.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": SNAPSHOT_VERSION,
                "scope": asdict(_SCOPE),
                "tables": snapshot,
            }
        )
    )
    policy.write_text(
        json.dumps(
            {
                "schema_version": "analytics_fact_policy.v1",
                "thresholds": {},
                "training": {
                    "split": "train",
                    "scope": {},
                    "inputs": {"ingest": ledger.input_configuration},
                },
                "groups": [],
            }
        )
    )
    output = tmp_path / "qa"
    args = [
        "generate",
        "--snapshot",
        str(path),
        "--policy",
        str(policy),
        "--output",
        str(output),
    ]
    assert main(args) == 0
    assert not (output / "test.jsonl").exists()
    rows = (output / "train.jsonl").read_text().splitlines()
    assert {json.loads(row)["v4_manifest_sha256"] for row in rows} == {"b" * 64}
    records = [LedgerQaRecord.model_validate_json(row) for row in rows]
    assert {row.question_type for row in records} == set(ALL_QUESTION_TYPES)
    registry = Registry.model_validate(
        {
            "schema_version": 1,
            "models": [],
            "datasets": [
                {
                    "dataset_id": "qa-fixture",
                    "version": "fixture-v1",
                    "kind": "db_qa",
                    "manifest": {
                        "path": "qa/manifest.json",
                        "sha256": sha256((output / "manifest.json").read_bytes()).hexdigest(),
                    },
                    "splits": ["train"],
                }
            ],
        }
    )
    balanced = [
        json.loads(line)
        for line in (output / "train_balanced.jsonl").read_text().splitlines()
    ]
    samples = registry.list_samples("qa-fixture", "train", data_root=tmp_path)
    assert [sample.sample_id for sample in samples] == [
        f"{row['record']['variant_id']}/repeat-{row['repeat_index']}"
        for row in balanced
    ]
    with pytest.raises(FileExistsError):
        main(args)

    label = snapshot["point_outcome_gt_labels"][0]
    label["evidence_json"] = {"sequence_binding": {"projection_id": None}}
    snapshot["point_outcome_gt_releases"].append({"id": 2, "gt_sha256": _GT_SHA_V2})
    snapshot["point_outcome_gt_labels"].append({**label, "id": 1299, "release_id": 2})
    path.write_text(json.dumps({"schema_version": SNAPSHOT_VERSION, "scope": asdict(_SCOPE), "tables": snapshot}))
    with pytest.raises(ValueError, match="--gt-release-sha256"):
        main([*args[:-1], str(tmp_path / "ambiguous")])
    assert main([*args[:-1], str(tmp_path / "selected"), "--gt-release-sha256", _GT_SHA_V1]) == 0


def test_score_cli_reads_saved_v2_and_v3_records(tmp_path: Path) -> None:
    # Spell the saved fields independently of the generator and current models.
    record = {
        "variant_id": "variant",
        "question_type": "interval_shot_count",
        "split": "val",
        "dataset_id": "example",
        "video_id": "video_000",
        "clip_id": "clip_000",
        "match_point_key": "p000",
        "target_frames": [0],
        "question": "How many shots are in this rally?",
        "answer": {"answer_type": "integer", "value": 3, "answer_bucket": "3"},
        "window": {
            "clip_id": "clip_000",
            "start_frame": 0,
            "stop_frame": 2,
            "start_global_sec": 0.0,
            "stop_global_sec": 0.5,
            "extends_beyond_clip_end": False,
            "fps": 4.0,
            "sampling_mode": "uniform",
            "sample_frames": [0, 1],
            "sample_relative_sec": [0.0, 0.25],
            "camera_ids": ["cam0"],
            "camera_origins": {"cam0": _camera_origins(0, 2, 4.0)[0]},
            "camera_physical_frame_spans": {"cam0": [0, 1]},
            "layout": "separate",
            "cell_size": [32, 32],
            "composed_size": [32, 32],
            "estimated_video_tokens": 1,
        },
        "snapshot_sha256": "a" * 64,
        "v4_manifest_sha256": "b" * 64,
    }
    source = {"table": "ball_events", "row_id": 1}
    saved_rows = [
        {
            **record,
            "question_id": "saved-v2",
            "schema_version": "event_vlm.db_qa_record.v2",
            "evidence": [{**source, "role": "shot", "provenance": "annotation"}],
            "provenance_tier": "tier2_derived",
            "provenance_tags": ["annotation"],
        },
        {
            **record,
            "question_id": "saved-v3",
            "schema_version": "event_vlm.db_qa_record.v3",
            "anchor_events": ["event-1"],
            "evidence": [{
                "record_id": "contact-1",
                "kind": "contact_kind",
                "adoption_basis": "confirmed",
                "source": {**source, "field": "kind", "kind": "annotation"},
            }],
        },
    ]
    records_path = tmp_path / "saved.jsonl"
    records_path.write_text(
        "".join(json.dumps(row) + "\n" for row in saved_rows), encoding="utf-8",
    )
    predictions_path = tmp_path / "predictions.jsonl"
    predictions_path.write_text(
        '{"question_id":"saved-v2","prediction":"3"}\n'
        '{"question_id":"saved-v3","prediction":"4"}\n',
        encoding="utf-8",
    )
    output = tmp_path / "scores.json"

    assert main([
        "score", "--records", str(records_path),
        "--predictions", str(predictions_path), "--output", str(output),
    ]) == 0

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["overall"]["count"] == 2
    assert report["overall"]["parse_errors"] == 0
    assert report["by_provenance_tier"]["tier2_derived"]["accuracy"] == 1.0
    assert report["by_adoption_basis"]["confirmed"]["accuracy"] == 0.0


def test_annotation_policy_selects_annotation_facts_in_a_reviewed_snapshot(
    tmp_path: Path,
) -> None:
    snapshot = _minimal_snapshot()
    _project(snapshot)
    snapshot["ingest_runs"][0]["summary_json"]["input_mode"] = "annotated_sequence"
    snapshot["point_outcome_gt_labels"][0]["evidence_json"] = {
        "sequence_binding": {"projection_id": None},
    }
    annotation = project_facts(snapshot, _SCOPE, reviewed=False)
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps({
        "schema_version": SNAPSHOT_VERSION,
        "scope": asdict(_SCOPE),
        "tables": snapshot,
    }))
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({
        "schema_version": "analytics_fact_policy.v1",
        "thresholds": {},
        "training": {
            "split": "train",
            "scope": {},
            "inputs": {
                "ingest": annotation.input_configuration,
                "statistics_mode": "annotated_sequence",
            },
        },
        "groups": [],
    }))
    output = tmp_path / "qa"
    assert main([
        "generate", "--snapshot", str(path), "--policy", str(policy),
        "--output", str(output),
    ]) == 0
    assert (output / "train.jsonl").stat().st_size > 0


@pytest.mark.parametrize(
    ("has_v2", "override", "error"),
    [
        (True, None, None),
        (True, _GT_SHA_V1, "GT release differs from the reviewed fact policy"),
        (False, None, "Expected one outcome GT release with the requested SHA-256"),
    ],
    ids=("uses-policy-pin", "rejects-override", "rejects-missing-release"),
)
def test_reviewed_qa_cli_requires_the_policy_gt(
    tmp_path: Path, has_v2: bool, override: str | None, error: str | None
) -> None:
    snapshot = _minimal_snapshot()
    _project(snapshot)
    snapshot["ingest_runs"][0]["summary_json"]["input_mode"] = "annotated_sequence"
    label = snapshot["point_outcome_gt_labels"][0]
    label["evidence_json"] = {"sequence_binding": {"projection_id": None}}
    if has_v2:
        snapshot["point_outcome_gt_releases"].append({"id": 2, "gt_sha256": _GT_SHA_V2})
        snapshot["point_outcome_gt_labels"].append({
            **label, "release_id": 2, "id": 1299, "terminal_cause": "out_wide",
        })
    ingest = project_facts(snapshot, _SCOPE, reviewed=False).input_configuration
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps({
        "schema_version": SNAPSHOT_VERSION,
        "scope": asdict(_SCOPE),
        "tables": snapshot,
    }))
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({
        "schema_version": "analytics_fact_policy.v1",
        "thresholds": {},
        "training": {
            "split": "train",
            "scope": {},
            "inputs": {
                "ingest": ingest,
                "statistics_mode": "reviewed_sequence",
                "outcome_gt": {
                    "gt_sha256": _GT_SHA_V2,
                    "sources": ["human_reviewed", "human_corrected"],
                    "min_confidence": "high",
                },
            },
        },
        "groups": [],
    }))
    output = tmp_path / "qa"
    args = [
        "generate",
        "--snapshot",
        str(path),
        "--policy",
        str(policy),
        "--output",
        str(output),
    ]
    if override is not None:
        args.extend(("--gt-release-sha256", override))
    if error is not None:
        with pytest.raises(ValueError, match=error):
            main(args)
        assert not output.exists()
        return
    assert main(args) == 0
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["gt_release_sha256"] == _GT_SHA_V2
    causes = [
        row.answer.value
        for line in (output / "train.jsonl").read_text().splitlines()
        if (row := LedgerQaRecord.model_validate_json(line)).question_type == "point_terminal_cause"
    ]
    assert causes == ["out_wide"]


def _write_color_mp4(
    path: Path, frame_colors: list[tuple[int, int, int]], fps: int = 10
) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "yuv420p"
        for rgb in frame_colors:
            arr: np.ndarray[Any, Any] = np.zeros((16, 16, 3), dtype=np.uint8)
            arr[:, :, 0] = rgb[0]
            arr[:, :, 1] = rgb[1]
            arr[:, :, 2] = rgb[2]
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_major2_camera_sync_offset_media_hash_and_eof_rejection(tmp_path: Path) -> None:
    # cam0 starts at physical frame 0 (offset 0s), cam1 starts at physical frame 10 (offset 1s at 10fps).
    # Put bright red (220, 20, 20) at synced clip frames 0..9 -> cam0 frames 0..9, cam1 frames 10..19.
    # Put blue (20, 20, 220) at cam1 frames 0..9 so unsynced decoding would read blue instead of red!
    red = (220, 20, 20)
    blue = (20, 20, 220)
    _write_color_mp4(tmp_path / "cam0.mp4", [red] * 12, fps=10)
    _write_color_mp4(tmp_path / "cam1.mp4", [blue] * 10 + [red] * 12, fps=10)
    sha0 = sha256_file_stream(tmp_path / "cam0.mp4")
    sha1 = sha256_file_stream(tmp_path / "cam1.mp4")

    snap = _minimal_snapshot()
    snap["clips"] = [
        {
            "id": 10,
            "clip_id": "video_000/clip_000",
            "split": "train",
            "global_start_sec": 0.0,
            "global_end_sec": 1.0,
            "fps": 10.0,
            "num_frames": 10,
            "metadata_json": {
                "camera_origins": [
                    {
                        "camera_id": "cam0",
                        "offset_sec": 0.0,
                        "source_fps": 10.0,
                        "source_frame_start": 0,
                        "source_frame_end": 9,
                    },
                    {
                        "camera_id": "cam1",
                        "offset_sec": 1.0,
                        "source_fps": 10.0,
                        "source_frame_start": 10,
                        "source_frame_end": 19,
                    },
                ],
                "unlabelable_intervals": [],
            },
        }
    ]
    snap["points"] = [snap["points"][0]]
    snap["ball_events"] = [
        {
            "id": 1001,
            "clip_id": 10,
            "source_event_id": "e001",
            "frame": 5,
            "time_s": 0.5,
            "kind": "shot",
            "subtype": "serve_overhead",
            "status": "certain",
            "court_side": 1,
            "adopted": True,
            "in_point": True,
        }
    ]
    for name in (
        "shot_hitter_estimates",
        "shot_geometry_features",
        "net_plane_crossings",
        "player_position_samples",
    ):
        snap[name] = []
    snap["point_outcome_gt_labels"] = []
    snap["point_outcome_gt_serve_attempts"] = []

    recs, _ = _generate(
        snap,
        snapshot_sha256=_FAKE_SHA,
        available_cameras=("cam0", "cam1"),
        min_cameras=2,
        max_cameras=2,
        media_sha256_by_camera={"cam0": sha0, "cam1": sha1},
    )
    rec = next(r for r in recs if r.question_type == "contact_classification")
    payloads = decode_raw_video_payloads(rec, tmp_path)
    assert len(payloads) == 2
    # Both cam0 and cam1 must decode RED (R > 150, B < 80), proving offset sync works!
    for p in payloads:
        assert float(p.frames[:, :, :, 0].mean()) > 150.0
        assert float(p.frames[:, :, :, 2].mean()) < 80.0

    # Tampered media SHA-256 must fail loudly.
    bad_rec = rec.model_copy(
        update={"media_sha256": {**rec.media_sha256, "cam0": "0" * 64}}
    )
    with pytest.raises(ValueError, match="Media SHA-256 mismatch"):
        decode_raw_video_payloads(bad_rec, tmp_path)

    # Premature EOF must raise RuntimeError instead of duplicating the last frame.
    _write_color_mp4(tmp_path / "cam0.mp4", [red] * 3, fps=10)
    with pytest.raises(RuntimeError, match="Premature EOF"):
        decode_raw_video_payloads(rec, tmp_path, verify_media_sha256=False)


def test_major6_sampler_train_only_and_sft_mixed_encoding() -> None:
    snap = _minimal_snapshot()
    recs, _ = _generate(snap, snapshot_sha256=_FAKE_SHA, camera_seed=3668)

    # Passing mixed train+val records into the training sampler must raise ValueError.
    with pytest.raises(ValueError, match="split='train' only"):
        sample_balanced_rounds(recs, seed=3668, rounds=1, for_training=True)

    train_recs = [r for r in recs if r.split == "train"]
    val_rec = next(r for r in recs if r.split == "val")

    # Fake M2-like VlmInputs checking video slot count, assistant+EOS supervision, and packing.
    class _FakeInputs:
        spec = SimpleNamespace(revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
        context_length = 8192

        def encode_chat(
            self,
            messages: list[dict[str, Any]],
            *,
            videos: Any,
            assistant_text: str | None,
            enable_thinking: bool = False,
        ) -> dict[str, torch.Tensor]:
            v_slots = sum(
                1 for item in messages[0]["content"] if item["type"] == "video"
            )
            assert v_slots == len(videos)
            assert assistant_text is not None
            prompt_len = 10 + 4 * v_slots
            ans_len = max(2, len(assistant_text.split()) + 1)  # answer + EOS
            total = prompt_len + ans_len
            input_ids = torch.arange(1, total + 1, dtype=torch.long).unsqueeze(0)
            labels = torch.full((1, total), -100, dtype=torch.long)
            labels[0, prompt_len:] = input_ids[0, prompt_len:]
            return {
                "input_ids": input_ids,
                "attention_mask": torch.ones((1, total), dtype=torch.long),
                "labels": labels,
                "video_grid_thw": torch.tensor([[1, 2, 2]] * v_slots, dtype=torch.long),
            }

        def count_tokens(self, batch: dict[str, torch.Tensor]) -> TokenCounts:
            total = int(batch["input_ids"].shape[1])
            v_tokens = int(batch["video_grid_thw"].shape[0]) * 4
            return TokenCounts(
                total_tokens=total, image_tokens=0, video_tokens=v_tokens
            )

    adapter = ModelAdapter(_FakeInputs())  # type: ignore[arg-type]

    # Val record must be rejected by encode_db_qa_for_sft.
    with pytest.raises(ValueError):
        encode_db_qa_for_sft(val_rec, adapter, build_synthetic_video_payloads(val_rec))

    # Encode a contact_classification (A1-equivalent) + a non-contact DB QA and pack together.
    a1_like = next(r for r in train_recs if r.question_type == "contact_classification")
    db_qa = next(r for r in train_recs if r.question_type == "point_winner_side")
    enc_a1 = encode_db_qa_for_sft(
        a1_like, adapter, build_synthetic_video_payloads(a1_like), max_length=8192
    )
    enc_qa = encode_db_qa_for_sft(
        db_qa, adapter, build_synthetic_video_payloads(db_qa), max_length=8192
    )
    assert enc_a1.tokens.output >= 2
    assert enc_qa.tokens.output >= 2
    # Only assistant + EOS positions carry non-(-100) labels.
    assert int((enc_qa.batch["labels"] != -100).sum().item()) == enc_qa.tokens.output
    packs = list(pack_chats([enc_a1, enc_qa], max_length=8192))
    assert len(packs) == 1
    assert packs[0].boundaries == (0, enc_a1.length, enc_a1.length + enc_qa.length)


def test_major7_scorer_rejects_precision_loss_and_overflow_without_crashing() -> None:
    snap = _minimal_snapshot()
    recs, _ = _generate(snap, snapshot_sha256=_FAKE_SHA, camera_seed=3668)
    int_rec = next(r for r in recs if r.question_type == "net_zone_player_count")
    sec_rec = next(r for r in recs if r.question_type == "shot_to_bounce_duration")

    # Near-integer float string must NOT round to integer match.
    ok, parse_err, _, _ = score_answer(
        int_rec.answer, f"{int_rec.answer.value}.0000000000000000001"
    )
    assert ok is False and parse_err is True

    # 400-digit integer JSON must NOT raise OverflowError or crash score_predictions.
    huge_json = '{"answer": ' + ("9" * 400) + "}"
    ok_h, err_h, _, _ = score_answer(int_rec.answer, huge_json)
    assert ok_h is False and err_h is True

    ok_s, err_s, _, _ = score_answer(sec_rec.answer, huge_json)
    assert ok_s is False and err_s is True
    ok_inf, err_inf, _, _ = score_answer(sec_rec.answer, "1e400")
    assert ok_inf is False and err_inf is True
    ok_nan, err_nan, _, _ = score_answer(sec_rec.answer, "NaN")
    assert ok_nan is False and err_nan is True

    # score_predictions completes cleanly even when one prediction is huge/malformed.
    preds = {r.question_id: format_assistant_answer(r.answer) for r in recs}
    preds[int_rec.question_id] = huge_json
    preds[sec_rec.question_id] = "1e400"
    summary = score_predictions(recs, preds)
    assert summary["overall"]["parse_errors"] == 2
    assert summary["overall"]["count"] == len(recs)

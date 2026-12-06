"""Unit tests for analytics-DB video QA generation, sampling, guards, and scoring."""

from __future__ import annotations

from typing import Any

import pytest

from src.tasks.event_vlm.db_qa import (
    ALL_QUESTION_TYPES,
    build_db_qa_messages,
    build_synthetic_video_payloads,
    format_assistant_answer,
    generate_db_qa_records,
    sample_balanced_rounds,
    score_answer,
    score_predictions,
)

_FAKE_SHA = "a" * 64


def _minimal_snapshot() -> dict[str, Any]:
    """Synthetic snapshot exercising all 12 QA types plus test/uncertain filtering."""
    fps = 60.0
    return {
        "ingest_runs": [
            {
                "id": 1,
                "dataset_id": "meiji_4cam",
                "video_id": "video_000",
                "v4_manifest_sha256": "b" * 64,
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
            },
            {
                "id": 20,
                "clip_id": "video_000/clip_001",
                "split": "val",
                "global_start_sec": 26.0,
                "global_end_sec": 32.0,
                "fps": fps,
                "num_frames": 360,
            },
            {
                "id": 30,
                "clip_id": "video_000/clip_002",
                "split": "test",
                "global_start_sec": 35.0,
                "global_end_sec": 41.0,
                "fps": fps,
                "num_frames": 360,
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
            # Clip 10 (train): serve (side 1), bounce, return (side -1), shot2 (side 1)
            {
                "id": 1001,
                "clip_id": 10,
                "source_event_id": "e001",
                "frame": 60,
                "time_s": 1.0,
                "kind": "serve",
                "subtype": "overhand_serve",
                "status": "certain",
                "court_side": 1,
                "adopted_in_v4": True,
                "in_point": True,
            },
            {
                "id": 1002,
                "clip_id": 10,
                "source_event_id": "e002",
                "frame": 90,
                "time_s": 1.5,
                "kind": "bounce",
                "subtype": "court_bounce",
                "status": "certain",
                "court_side": -1,
                "adopted_in_v4": True,
                "in_point": True,
            },
            {
                "id": 1003,
                "clip_id": 10,
                "source_event_id": "e003",
                "frame": 120,
                "time_s": 2.0,
                "kind": "shot",
                "subtype": "forehand_stroke",
                "status": "certain",
                "court_side": -1,
                "adopted_in_v4": True,
                "in_point": True,
            },
            {
                "id": 1004,
                "clip_id": 10,
                "source_event_id": "e004",
                "frame": 180,
                "time_s": 3.0,
                "kind": "shot",
                "subtype": "backhand_stroke",
                "status": "probable",
                "court_side": 1,
                "adopted_in_v4": True,
                "in_point": True,
            },
            # Excluded event: must never be emitted as positive teacher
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
                "adopted_in_v4": False,
                "in_point": False,
            },
            # Clip 20 (val): one serve
            {
                "id": 2001,
                "clip_id": 20,
                "source_event_id": "e001",
                "frame": 60,
                "time_s": 1.0,
                "kind": "serve",
                "subtype": "overhand_serve",
                "status": "certain",
                "court_side": 1,
                "adopted_in_v4": True,
                "in_point": True,
            },
            # Clip 30 (test): must never be emitted
            {
                "id": 3001,
                "clip_id": 30,
                "source_event_id": "e001",
                "frame": 60,
                "time_s": 1.0,
                "kind": "serve",
                "subtype": "overhand_serve",
                "status": "certain",
                "court_side": 1,
                "adopted_in_v4": True,
                "in_point": True,
            },
        ],
        "shot_hitter_estimates": [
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
            {"id": 701, "clip_id": 10, "event_id": 1001, "phase": "serve_contact", "slot": 0, "zone": "behind_baseline"},
            {"id": 702, "clip_id": 10, "event_id": 1001, "phase": "serve_contact", "slot": 1, "zone": "net_to_service_line"},
            {"id": 703, "clip_id": 10, "event_id": 1001, "phase": "serve_contact", "slot": 2, "zone": "net_to_service_line"},
            {"id": 704, "clip_id": 10, "event_id": 1001, "phase": "serve_contact", "slot": 3, "zone": "behind_baseline"},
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
            # Estimated/uncertain geometry must not produce observed line_call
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
        "point_outcome_gt_serve_attempts": [
            {
                "id": 1101,
                "clip_id": 10,
                "ball_event_id": 1001,
                "attempt_index": 0,
                "result": "in",
                "result_basis": "returned_after_bounce",
            },
            {
                "id": 1102,
                "clip_id": 10,
                "ball_event_id": 1003,
                "attempt_index": 1,
                "result": "unknown",
                "result_basis": "unknown",
            },
        ],
        "point_outcome_gt_labels": [
            {
                "id": 1201,
                "clip_id": 10,
                "terminal_cause": "net_error",
                "deciding_contact_event_id": 1004,
                "terminal_frame": 330,
                "winner_team": "B",
                "confidence": "high",
                "label_source_kind": "human_reviewed",
            },
            {
                "id": 1202,
                "clip_id": 20,
                "terminal_cause": "out_long",
                "deciding_contact_event_id": 2001,
                "terminal_frame": 330,
                "winner_team": "B",
                "confidence": "low",
                "label_source_kind": "ai_draft",
            },
        ],
    }


def test_generate_all_12_types_determinism_and_test_exclusion() -> None:
    snap = _minimal_snapshot()
    recs_a = generate_db_qa_records(snap, snapshot_sha256=_FAKE_SHA, camera_seed=3668)
    recs_b = generate_db_qa_records(snap, snapshot_sha256=_FAKE_SHA, camera_seed=3668)
    assert recs_a == recs_b

    # All 12 question types generated on train
    train_qtypes = {r.question_type for r in recs_a if r.split == "train"}
    assert train_qtypes == set(ALL_QUESTION_TYPES)

    # Test split is strictly excluded
    assert all(r.split in ("train", "val") for r in recs_a)
    assert all(r.clip_id != "video_000/clip_002" for r in recs_a)

    # Excluded ball_event (1005) and uncertain landing (802) never leak in
    all_ev_refs = {(e.table, e.row_id) for r in recs_a for e in r.evidence}
    assert ("ball_events", 1005) not in all_ev_refs
    assert ("shot_geometry_features", 802) not in all_ev_refs
    assert ("point_outcome_gt_serve_attempts", 1102) not in all_ev_refs

    # Probable event & ai_draft/low GT are tagged as tier3_uncertain
    e004_rec = next(
        r
        for r in recs_a
        if r.question_type == "contact_classification" and r.target_frames == (180,)
    )
    assert e004_rec.provenance_tier == "tier3_uncertain"

    val_winner = next(
        r for r in recs_a if r.split == "val" and r.question_type == "point_winner_side"
    )
    assert val_winner.provenance_tier == "tier3_uncertain"

    # Reject explicit test split request
    with pytest.raises(ValueError):
        generate_db_qa_records(snap, snapshot_sha256=_FAKE_SHA, allowed_splits=("test",))  # type: ignore[arg-type]


def test_post_point_reaction_window_respects_next_clip_guard() -> None:
    snap = _minimal_snapshot()
    recs = generate_db_qa_records(snap, snapshot_sha256=_FAKE_SHA, camera_seed=3668)

    # Clip 10 ends at 16.0s, next clip starts at 26.0s -> guard is 24.0s.
    # terminal_frame=330 (15.5s) + 4.0s reaction = 19.5s > 16.0s (extends past clip end safely).
    train_winner = next(
        r for r in recs if r.split == "train" and r.question_type == "point_winner_side"
    )
    assert train_winner.window.extends_beyond_clip_end is True
    assert train_winner.window.next_clip_guard_sec == pytest.approx(24.0)
    assert train_winner.window.stop_global_sec <= 24.0

    # Clip 20 ends at 32.0s, next clip (test!) starts at 35.0s -> guard is 33.0s.
    # terminal_frame=330 (31.5s) + 4.0s would be 35.5s (overlapping test!), so it MUST be clamped <= 33.0s.
    val_winner = next(
        r for r in recs if r.split == "val" and r.question_type == "point_winner_side"
    )
    assert val_winner.window.next_clip_guard_sec == pytest.approx(33.0)
    assert val_winner.window.stop_global_sec <= 33.0 + 1e-6


def test_rejects_cross_split_point_leak_and_overlapping_clips() -> None:
    leaked = _minimal_snapshot()
    leaked["points"][1]["match_point_key"] = "m0:p000"  # same as train clip 10
    with pytest.raises(ValueError, match="Cross-split"):
        generate_db_qa_records(leaked, snapshot_sha256=_FAKE_SHA)

    overlapping = _minimal_snapshot()
    overlapping["clips"][1]["global_start_sec"] = 15.0  # overlaps clip 10 (10..16)
    with pytest.raises(ValueError, match="Overlapping clip"):
        generate_db_qa_records(overlapping, snapshot_sha256=_FAKE_SHA)


def test_balanced_sampler_scoring_and_sft_bridge() -> None:
    snap = _minimal_snapshot()
    recs = generate_db_qa_records(snap, snapshot_sha256=_FAKE_SHA, camera_seed=3668)
    train_recs = [r for r in recs if r.split == "train"]

    sampled, report = sample_balanced_rounds(
        train_recs, seed=3668, rounds=2, max_per_bucket=1, max_per_question_type=10
    )
    assert report.total_sampled_records == len(sampled)
    assert any(item.repeat_index == 2 for item in sampled)

    # Round-trip scoring and SFT bridge message/payload alignment
    preds = {r.question_id: format_assistant_answer(r.answer) for r in recs}
    scored = score_predictions(recs, preds)
    assert scored["overall"]["accuracy"] == 1.0
    assert scored["overall"]["parse_errors"] == 0

    for rec in train_recs:
        messages = build_db_qa_messages(rec)
        video_items = [c for c in messages[0]["content"] if c["type"] == "video"]
        payloads = build_synthetic_video_payloads(rec)
        assert len(video_items) == len(payloads)
        expected_w, expected_h = rec.window.composed_size
        assert payloads[0].frames.shape == (
            len(rec.window.sample_frames),
            expected_h,
            expected_w,
            3,
        )

    # Tolerance boundary check for seconds scorer
    dur_rec = next(r for r in train_recs if r.question_type == "shot_to_bounce_duration")
    ok_in, err_in, _, _ = score_answer(dur_rec.answer, f"{dur_rec.answer.value + 0.12:.3f}")
    ok_out, err_out, _, _ = score_answer(dur_rec.answer, f"{dur_rec.answer.value + 0.25:.3f}")
    assert ok_in is True and err_in is False
    assert ok_out is False and err_out is False

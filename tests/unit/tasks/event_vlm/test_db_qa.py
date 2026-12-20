"""Unit tests for analytics-DB video QA generation, sync decoding, guards, SFT bridge, and scoring."""

from __future__ import annotations

from dataclasses import replace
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
from src.tasks.event_vlm.db_qa.schema import DbQaQuestionType, LedgerQaRecord
from src.tasks.event_vlm.sft.adapters import ModelAdapter, pack_chats
from src.tasks.event_vlm.vlm_inputs import TokenCounts
from src.tennis_scene.analytics.facts.contracts import (
    Candidate,
    Chain,
    Decision,
    FactKind,
    FactLedger,
    FactRecord,
)
from src.tennis_scene.analytics.facts.policy import (
    FactPolicy,
    PolicyDecision,
    group_key,
)
from src.tennis_scene.analytics.facts.qa_exclusions import qa_exclusion_reasons
from src.tennis_scene.analytics.facts.readings import (
    AdoptionBasis,
    ReadingMode,
    read_view,
)
from tests.support.tasks.event_qa import (
    _FAKE_SHA,
    _GT_SHA_V1,
    _GT_SHA_V2,
    _camera_origins,
    _minimal_snapshot,
    _project,
)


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

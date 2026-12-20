from __future__ import annotations

from typing import Any

from src.tennis_scene.analytics.facts.contracts import (
    FactLedger,
    Scope,
)
from src.tennis_scene.analytics.facts.reader import project_facts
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

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from src.tennis_scene.ball_event_labels import EventSource
from src.tennis_scene.schema import SceneResult


@pytest.fixture
def v5_scene(four_player_v4: SceneResult) -> SceneResult:
    return replace(
        four_player_v4,
        metadata={
            **four_player_v4.metadata,
            "scene_schema_version": 5,
            "player_identities": {
                "version": 1,
                "identity_scope": "fixture/video_000",
                "source": "annotation",
                "registry_version": 2,
                "registry_ids": ["player_01", "player_02", "player_03", "player_04"],
                "statuses": ["accepted", "unresolved", "new_identity", "mixed_track"],
                "method": "visual",
                "margin_kind": "none",
                "links_manifest_sha256": "a" * 64,
                "per_player": [
                    {
                        "local_player_index": 0, "player_track_id": 21, "status": "accepted",
                        "global_player_id": "player_02", "purity": "pure", "frame_intervals": [],
                        "reason": "visual",
                    },
                    {
                        "local_player_index": 1, "player_track_id": 7, "status": "mixed_track",
                        "global_player_id": None, "purity": "mixed", "reason": "upstream_mixed_track",
                        "frame_intervals": [
                            {"start_frame": 0, "end_frame": 1, "global_player_id": "player_04"},
                            {"start_frame": 2, "end_frame": 3, "global_player_id": "player_02"},
                        ],
                    },
                    {
                        "local_player_index": 2, "player_track_id": 15, "status": "unresolved",
                        "global_player_id": None, "purity": "unknown", "frame_intervals": [],
                        "reason": "occluded",
                    },
                    {
                        "local_player_index": 3, "player_track_id": 43, "status": "new_identity",
                        "global_player_id": None, "purity": "pure", "frame_intervals": [],
                        "reason": "out_of_registry",
                    },
                ],
            },
        },
        player_global_id_index=np.array([1, -1, -1, -1], dtype=np.int32),
        player_identity_status=np.array([0, 3, 1, 2], dtype=np.uint8),
        player_identity_score=np.zeros(4, dtype=np.float32),
        player_identity_margin=np.zeros(4, dtype=np.float32),
        player_frame_global_id_index=np.array(
            [[1, 1, 1], [3, -1, 1], [-1, -1, -1], [-1, -1, -1]], dtype=np.int32,
        ),
    )


def _v5_with_prediction(scene: SceneResult, source: EventSource) -> SceneResult:
    prediction: SceneResult = _v3(scene, source)
    return replace(
        prediction, metadata={**prediction.metadata, "scene_schema_version": 5},
        ball_event_status=None, ball_event_frame_uncertainty=None, ball_event_in_point=None,
        ball_event_subtype=None, ball_event_side=None,
    )


def _v3(scene: SceneResult, source: EventSource) -> SceneResult:
    provenance: dict[str, Any] = {"code_commit": "a" * 40}
    columns = {}
    if source == "annotation":
        provenance.update(annotation_sha256="b" * 64, labeler="chatgpt", labeler_original="ChatGPT")
        columns = {
            "ball_event_status": np.array([0, 2], np.uint8),
            "ball_event_frame_uncertainty": np.array([3, 255], np.uint8),
            "ball_event_in_point": np.array([True, False]),
            "ball_event_subtype": np.array([0, 5], np.uint8),
            "ball_event_side": np.array([-1, 0], np.int8),
        }
    else:
        provenance.update({"thresholds": {"separation_s": .1}} if source == "rule" else {"checkpoint_sha256": "c" * 64})
        columns["ball_event_score"] = np.array([.7, .2], np.float32)
    return replace(scene,
        metadata={**scene.metadata, "scene_schema_version": 3, "ball_events": {
            "version": 1, "source": source, "classes": ["shot", "bounce", "net"],
            "statuses": ["certain", "probable", "uncertain"],
            "subtypes": ["serve", "groundstroke", "volley", "smash", "let_cord", "net_fault", "other", None],
            "provenance": provenance,
        }},
        ball_event_frame=np.array([0, 2], np.int32),
        ball_event_kind=np.array([0, 2], np.uint8),
        ball_event_coverage=np.array([True, True, False]),
        **columns,
    )

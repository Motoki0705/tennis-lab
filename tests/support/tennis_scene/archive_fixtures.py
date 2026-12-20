from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from src.tennis_scene.ball_event_labels import EventSource
from src.tennis_scene.schema import (
    SceneResult,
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

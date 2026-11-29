from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from src.tennis_scene.analytics.events import (
    EventStream,
    StreamEvent,
    statistically_eligible,
)
from src.tennis_scene.analytics.geometry import GeometryEvent
from src.tennis_scene.analytics.input_policy import InputPolicy


def test_annotation_adoption_and_statistical_eligibility_are_independent() -> None:
    contact = GeometryEvent("reviewed", 3, "net", "net_in", status="certain")
    record = StreamEvent(contact, statistical_eligible=False, adopted_in_v4=True)
    stream = EventStream("annotation", "v4", "2", "a" * 64, 10, ((0, 6),), (record,))
    assert stream.status == "partial"
    assert record.adopted_in_v4 is True
    assert not statistically_eligible(
        {"adopted_in_v4": True, "statistical_eligible": False}
    )
    assert statistically_eligible({"adopted_in_v4": None, "statistical_eligible": True})
    with pytest.raises(ValueError, match="V4 adoption"):
        replace(stream, source_kind="model")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"coverage": ((0, 8), (7, 10))}, "ordered half-open intervals"),
        ({"frames": 7, "coverage": ((0, 7),)}, "frame disagrees"),
        ({"confidence": float("nan")}, "confidence"),
        ({"input_sha256": "a" * 63}, "SHA-256"),
    ],
)
def test_contact_stream_rejects_invalid_inputs(
    change: dict[str, Any], error: str
) -> None:
    event = StreamEvent(
        GeometryEvent("bounce:8", 8, "bounce", status="probable"), True, confidence=0.8
    )
    stream = EventStream(
        "rule", "contact-detector", "v1", "a" * 64, 10, ((0, 10),), (event,)
    )
    with pytest.raises(ValueError, match=error):
        replace(stream, **change)


def test_policy_validates_all_fact_sources_and_disallows_automatic_score_fallback() -> (
    None
):
    default = InputPolicy.for_mode("auto", event_source="rule", oracle=False)
    assert InputPolicy.from_record(default.to_record()) == default
    with pytest.raises(ValueError, match="forbidden score sources"):
        InputPolicy("auto", {**default.sources, "score": ("projects_json",)}, False)
    with pytest.raises(ValueError, match="Select one"):
        InputPolicy("auto", {**default.sources, "events": ("rule", "model")}, False)
    with pytest.raises(ValueError, match="Hybrid requires an explicit input policy"):
        InputPolicy.for_mode("hybrid")
    with pytest.raises(ValueError, match="rejects player_id"):
        default.require("player_id", "annotation")

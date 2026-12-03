"""Validate the evidence labels required on layered training rows."""

from __future__ import annotations

from hashlib import sha256

import pytest
from pydantic import ValidationError

from src.tasks.event_vlm.domain_corpus.schemas import TrainingRow, TrainingRowV1

_TEXT = "An airborne interception."
_ROW = {
    "id": "example",
    "text": _TEXT,
    "source_ids": ["guide"],
    "sport": "tennis",
    "language": "en",
    "topic_path": ["technique", "volley", "timing"],
    "data_type": "natural",
    "license": "CC-BY-4.0",
    "quality_status": "approved",
    "content_hash": sha256(_TEXT.encode()).hexdigest(),
    "split": "train",
}


def test_training_row_does_not_assign_new_audit_status_to_legacy_data() -> None:
    legacy = TrainingRowV1.model_validate(_ROW)
    assert legacy.quality_status == "approved"
    with pytest.raises(ValidationError) as missing:
        TrainingRow.model_validate(_ROW)
    assert {error["loc"] for error in missing.value.errors()} == {
        ("admission_layer",),
        ("audit_level",),
    }


@pytest.mark.parametrize(
    ("kind", "layer", "audit", "message"),
    [
        ("natural", "verified_knowledge", "group_sampled", "requires full_gate"),
        ("natural", "wide_text", "full_gate", "requires group_sampled"),
        ("synthetic", "wide_text", "group_sampled", "must agree on synthetic"),
        ("natural", "synthetic", "full_gate", "must agree on synthetic"),
    ],
)
def test_training_row_rejects_inconsistent_admission(
    kind: str, layer: str, audit: str, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        TrainingRow.model_validate(
            _ROW | {"data_type": kind, "admission_layer": layer, "audit_level": audit}
        )


@pytest.mark.parametrize("audit", ["full_gate", "group_sampled"])
def test_synthetic_row_records_the_audit_used(audit: str) -> None:
    row = TrainingRow.model_validate(
        dict(
            _ROW, data_type="synthetic", admission_layer="synthetic", audit_level=audit
        )
    )
    assert row.model_dump()["audit_level"] == audit

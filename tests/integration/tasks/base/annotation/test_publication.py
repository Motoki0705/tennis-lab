from pathlib import Path

import pytest

from src.tasks.base.annotation.artifacts import write_document
from src.tasks.base.annotation.contracts import (
    ArtifactRef,
    PublicationReceipt,
)
from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.publication import publish_directory
from tests.support.tasks.base.annotation.publication_fixtures import Snapshot


def test_publication_receipt_requires_one_explicit_teacher_input_and_preserves_legacy_bytes() -> None:
    reference = ArtifactRef(role="annotation", path="annotations/original.json", digest="a" * 64, size_bytes=10)
    payload = dict(task="ball", product="frames", request_id="b" * 64, base_snapshot=None,
                   snapshot=reference, adoptions=(), added_clips=("c" * 64,), reused_clips=())
    with pytest.raises(ValueError, match="adoption receipts or saved annotations"):
        PublicationReceipt(**payload)
    direct = PublicationReceipt(**dict(payload, annotations=(reference,)))
    assert direct.adoptions == ()
    assert PublicationReceipt.model_validate_json(direct.canonical_bytes()) == direct
    with pytest.raises(ValueError, match="one explicit teacher input mode"):
        PublicationReceipt(**dict(payload, annotations=(reference,), adoptions=(reference,)))
    with pytest.raises(ValueError, match="annotation revisions must be unique"):
        PublicationReceipt(**dict(payload, annotations=(reference, reference)))
    legacy = PublicationReceipt(**dict(payload, adoptions=(reference,)))
    assert "annotations" not in legacy.model_dump(mode="json")
    assert PublicationReceipt.model_validate_json(legacy.canonical_bytes()).canonical_bytes() == legacy.canonical_bytes()


def test_completed_snapshot_tamper_is_not_rebuilt(tmp_path: Path):
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    intent = write_document(
        layout, layout.path("campaigns", "intent.json"), Snapshot(value=1)
    )
    builds = []

    def build(*_):
        builds.append(True)
        return Snapshot(value=1)

    def validate(value, _):
        if value.value != 1:
            raise ValueError("snapshot changed")

    reference, _ = publish_directory(
        layout,
        "player_detection/example",
        intent,
        kind=Snapshot,
        build=build,
        validate=validate,
    )
    layout.artifact_path(reference).write_bytes(Snapshot(value=2).canonical_bytes())
    with pytest.raises(ValueError, match="snapshot changed"):
        publish_directory(
            layout,
            "player_detection/example",
            intent,
            kind=Snapshot,
            build=build,
            validate=validate,
        )
    assert builds == [True]

"""The release rule that admits a GT annotated against an earlier benchmark release."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pytest

from src.tennis_scene.analytics.db.outcome_gt import _release_lineage
from tests.support.tennis_scene.analytics_ingest import write_json

V4 = "4" * 64
OTHER = "9" * 64


@pytest.mark.parametrize(
    ("base", "annotation", "expected"),
    [
        ({"manifest_sha256": V4}, V4, "base_release"),
        ({"manifest_sha256": V4}, None, "same_release"),
        ({"manifest_sha256": V4}, OTHER, "neither the ingested release"),
        (V4, V4, "neither the ingested release"),
        (None, V4, "neither the ingested release"),
    ],
    ids=["declared_base", "same", "unrelated", "base_not_object", "no_base"],
)
def test_gt_pin_must_be_the_release_or_its_declared_base(
    tmp_path: Path, base: object, annotation: str | None, expected: str
) -> None:
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"version": 5, **({"base": base} if base else {})})
    pin = sha256(manifest.read_bytes()).hexdigest()
    pinned = pin if annotation is None else annotation
    if expected.endswith("_release"):
        assert _release_lineage(tmp_path, pin, pinned) == expected
        return
    with pytest.raises(ValueError, match=expected):
        _release_lineage(tmp_path, pin, pinned)


def test_lineage_rejects_a_manifest_that_is_not_the_pinned_release(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"base": {"manifest_sha256": V4}})
    pin = sha256(manifest.read_bytes()).hexdigest()
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="differs from --manifest-sha256"):
        _release_lineage(tmp_path, pin, V4)

"""The release rule that admits a GT annotated against an earlier benchmark release."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pytest

from src.tennis_scene.analytics.db.outcome_gt import _release_lineage
from tests.support.tennis_scene.analytics_ingest import write_json

V4 = "4" * 64
V5 = "5" * 64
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


@pytest.mark.parametrize(
    ("version", "pilot", "annotation", "accepted"),
    [
        ("v6", False, V4, True),
        ("v6", False, OTHER, False),
        ("v6", True, V4, False),
        ("v5", False, V4, False),
    ],
    ids=["published_v6", "unrelated_pin", "v6_pilot", "other_release"],
)
def test_v6_outcome_gt_uses_the_declared_v4_annotation_base(
    tmp_path: Path, version: str, pilot: bool, annotation: str, accepted: bool,
) -> None:
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {
        "benchmark_id": f"meiji_4cam/multiview-{version}",
        "pilot": pilot,
        "scene_schema_version": 4 if pilot else 5,
        "base": {"manifest_sha256": V5, "v4_manifest_sha256": V4},
    })
    pin = sha256(manifest.read_bytes()).hexdigest()
    if accepted:
        assert _release_lineage(tmp_path, pin, annotation) == "base_release"
    else:
        with pytest.raises(ValueError, match="neither the ingested release"):
            _release_lineage(tmp_path, pin, annotation)

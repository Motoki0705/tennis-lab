"""Identity output protection and detached tracking provenance."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tennis_scene.player_identity.descriptors import ClipAppearance
from src.tennis_scene.player_identity.export import write_identity_outputs
from src.tennis_scene.player_identity.linking import (
    ClipDescriptors,
    LinkingResult,
    link_players,
)
from src.tennis_scene.player_identity.linking_config import (
    CLIP_CACHED,
    PlayerIdentityLinkingConfig,
)
from src.tennis_scene.player_identity.meiji_tracking_inputs import (
    AUTO_LINK_INPUTS_FILE,
    GROUND_TRUTH_SHA256,
    IDENTITY_SCOPE,
    REGISTRY_IDS,
    V5_MANIFEST_SHA256,
)
from src.tennis_scene.player_identity.tracking_sidecars import (
    read_reviewed_annotation,
    validate_published_auto_links,
)
from src.tennis_scene.player_identity_schema import PLAYER_IDENTITY_STATUSES
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic

CLIP = "video_000/clip_013"
_history = import_module("knowledge.runs.run-i3114-meiji-t2-identity-review.tracking_identity")
TrackingAnnotations = _history.TrackingAnnotations
TrackingAutoLinks = _history.TrackingAutoLinks
TRACKING = "a" * 64
ARTIFACT = "b" * 64
DESCRIPTOR = "c" * 64
ANNOTATION = "d" * 64
REVIEW = "e" * 64
BUNDLE = "f" * 64


def _links() -> tuple[LinkingResult, PlayerIdentityLinkingConfig]:
    config = PlayerIdentityLinkingConfig.preset("match_default")
    vectors = np.eye(2, dtype=np.float64)[:, None, None, :]
    appearance = ClipAppearance(
        np.array([7, 4], dtype=np.int32),
        ("cam0",),
        CLIP_CACHED,
        "0" * 64,
        vectors,
        np.ones(vectors.shape[:-1], np.bool_),
        np.ones(2, np.float64),
    )
    return link_players(
        [ClipDescriptors(CLIP, 0.0, appearance)], config, identity_scope=IDENTITY_SCOPE
    ), config


def _inputs() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "source": "auto_link",
        "preset": "match_default",
        "tracking_sha256": TRACKING,
        "annotation_file_sha256": ANNOTATION,
        "visual_review_sha256": REVIEW,
        "review_bundle_sha256": BUNDLE,
        "clips": {
            CLIP: {"tracking_artifact_id": ARTIFACT, "tracking_sha256": DESCRIPTOR}
        },
    }


def _release(root: Path, descriptor: str) -> tuple[Path, str]:
    path = root / "manifest.json"
    write_json_atomic(
        path,
        {
            "benchmark_id": "meiji_4cam/multiview-v6",
            "scene_schema_version": 5,
            "pilot": False,
            "player_identities": {"annotation_sha256": ANNOTATION},
            "clips": [
                {
                    "clip_id": CLIP,
                    "tracking": {"artifact_id": ARTIFACT, "sha256": descriptor},
                    "player_track_ids": [7, 4],
                }
            ],
        },
    )
    return path, dual_sha256(path)


def test_annotation_write_rejects_alias_of_frozen_source(tmp_path: Path) -> None:
    frozen = tmp_path / "source"
    frozen.mkdir()
    original = frozen / "gt_cross_clip.json"
    original.write_bytes(b"frozen annotation")
    alias = tmp_path / "alias"
    alias.symlink_to(frozen, target_is_directory=True)
    annotation = TrackingAnnotations({"replacement": 1}, {"audit": 2}, (original,))
    with pytest.raises(ValueError, match="Output must be separate"):
        annotation.write(alias)
    assert original.read_bytes() == b"frozen annotation"
    assert list(frozen.iterdir()) == [original]


def test_auto_write_rejects_alias_of_frozen_release(tmp_path: Path) -> None:
    v5 = tmp_path / "v5"
    frozen = v5 / "videos" / "video_000"
    frozen.mkdir(parents=True)
    expected = {
        "identity_registry.json": b"registry",
        "player_identity_links.json": b"links",
    }
    for name, content in expected.items():
        (frozen / name).write_bytes(content)
    alias = tmp_path / "alias"
    alias.symlink_to(frozen, target_is_directory=True)
    result, config = _links()
    auto = TrackingAutoLinks(result, config, _inputs(), (v5,))
    with pytest.raises(ValueError, match="Output must be separate"):
        auto.write(alias, base_manifest_sha256=TRACKING)
    assert {path.name: path.read_bytes() for path in frozen.iterdir()} == expected


def test_unreviewed_annotation_cannot_be_written(tmp_path: Path) -> None:
    annotation = TrackingAnnotations({}, {"plan": True}, ())
    destination = tmp_path / "annotation"
    with pytest.raises(ValueError, match="annotation visual_review_sha256"):
        annotation.write(destination)
    assert not destination.exists()


@pytest.mark.parametrize("changed", [False, True])
def test_publish_checks_actual_tracking_reference_with_unchanged_local_ids(
    tmp_path: Path,
    changed: bool,
) -> None:
    manifest, pin = _release(tmp_path / "release", "0" * 64 if changed else DESCRIPTOR)
    result, config = _links()
    auto = TrackingAutoLinks(result, config, _inputs(), ())
    directory = tmp_path / "auto"
    if changed:
        with pytest.raises(ValueError, match="Release tracking references differ"):
            auto.write(directory, base_manifest_sha256=pin, release_manifest=manifest)
        assert not directory.exists()
        inputs = directory / AUTO_LINK_INPUTS_FILE
        write_json_atomic(inputs, _inputs())
        # Simulate links serialized by a caller that only stamped the manifest hash.
        digests = write_identity_outputs(
            directory,
            result,
            config,
            base_manifest_sha256=pin,
            tracking_sha256=TRACKING,
            identity_inputs_sha256=dual_sha256(inputs),
        )
        sidecars = digests.open(directory)
        assert [row["player_track_id"] for row in sidecars.per_clip[CLIP]] == [7, 4]
        with pytest.raises(
            ValueError, match=f"Release tracking references differ.*{CLIP}"
        ):
            validate_published_auto_links(
                sidecars, inputs, manifest, manifest_sha256=pin
            )
    else:
        sidecars = auto.write(
            directory, base_manifest_sha256=pin, release_manifest=manifest
        ).open(directory)
        inputs = directory / AUTO_LINK_INPUTS_FILE
        validate_published_auto_links(sidecars, inputs, manifest, manifest_sha256=pin)
        original_manifest = manifest.read_bytes()
        manifest.write_bytes(original_manifest + b"\n")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            validate_published_auto_links(
                sidecars, inputs, manifest, manifest_sha256=pin
            )
        manifest.write_bytes(original_manifest)
        inputs.write_bytes(inputs.read_bytes() + b"\n")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            validate_published_auto_links(
                sidecars, inputs, manifest, manifest_sha256=pin
            )


@pytest.mark.parametrize(
    ("review_pin", "bundle_pin", "message"),
    [
        (None, BUNDLE, "fixed visual review"),
        ("9" * 64, BUNDLE, "fixed visual review"),
        (REVIEW, None, "annotation review bundle"),
    ],
)
def test_link_and_compare_gate_require_a_fixed_review(
    tmp_path: Path,
    review_pin: str | None,
    bundle_pin: str | None,
    message: str,
) -> None:
    path = tmp_path / "gt_cross_clip.json"
    write_json_atomic(
        path,
        {
            "schema_version": 2,
            "benchmark_version": "multiview-v6",
            "base_manifest_sha256": V5_MANIFEST_SHA256,
            "identity_scope": IDENTITY_SCOPE,
            "source": "annotation",
            "annotation_sha256": GROUND_TRUTH_SHA256,
            "reid_model_independence": True,
            "visual_review_sha256": review_pin,
            "review_bundle_sha256": bundle_pin,
            "tracking_sha256": TRACKING,
            "registry_ids": list(REGISTRY_IDS),
            "registry_version": 1,
            "method": "reviewed",
            "margin_kind": "none",
            "statuses": list(PLAYER_IDENTITY_STATUSES),
        },
    )
    with pytest.raises(ValueError, match=message):
        read_reviewed_annotation(path, dual_sha256(path), visual_review_sha256=REVIEW)

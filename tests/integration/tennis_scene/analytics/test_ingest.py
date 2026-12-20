from __future__ import annotations

import pytest

from src.tennis_scene.analytics.ingest.match_reader import read_annotated_match
from src.tennis_scene.analytics.ingest.score_adapter import read_scores
from tests.support.tennis_scene.analytics_ingest import (
    IngestFixture,
    digest,
)
from tests.support.tennis_scene.ingest_cli import inputs as inputs


def test_match_preserves_source_event_ids_adoption_and_split(
    inputs: IngestFixture,
) -> None:
    release = read_annotated_match(
        inputs.root, manifest_sha256=digest(inputs.root / "manifest.json")
    )
    assert [(clip.clip_id, clip.split) for clip in release.clips] == [
        ("match_001/clip_009", "train"),
        ("match_001/clip_012", "val"),
        ("match_001/clip_030", "test"),
    ]
    early = release.clips[0]
    first = early.events[0]
    assert (first.source_event_id, first.frame, first.subtype, first.court_side) == (
        "e001",
        4,
        "serve_overhead",
        -1,
    )
    assert first.status == "certain"
    assert first.frame_uncertainty == 2
    assert first.evidence["id"] == "edited-e001"
    let_bounce = early.events[2]
    assert (
        let_bounce.source_event_id,
        let_bounce.adopted,
        let_bounce.in_point,
    ) == ("e003", True, False)
    assert let_bounce.excluded_reason is None
    excluded = early.events[-1]
    assert (excluded.source_event_id, excluded.adopted, excluded.in_point) == (
        "e008",
        False,
        False,
    )
    assert excluded.excluded_reason == "bounce after terminal net"
    assert excluded.evidence["old_in_point"] is True
    assert excluded.subtype is None
    assert early.coverage[32:36].tolist() == [True, False, False, True]


@pytest.mark.parametrize(
    "pattern",
    [
        "scene.npz",
        "scene.metadata.json",
        "event_detection.json",
        "array_0000.npy",
        "clip.json",
    ],
)
def test_corrupted_scene_files_fail_before_decoding(
    inputs: IngestFixture, pattern: str
) -> None:
    path = next(inputs.root.rglob(pattern))
    path.write_bytes(path.read_bytes() + b"extra unrecorded bytes")
    with pytest.raises(ValueError, match=r"(?i)SHA-256 mismatch|checksum mismatch"):
        read_annotated_match(
            inputs.root, manifest_sha256=inputs.manifest_sha256, verify_exports=True
        )


def test_checksum_inventory_must_identify_the_match_manifest(inputs: IngestFixture) -> None:
    sums = inputs.root / "SHA256SUMS"
    sums.write_text(sums.read_text().replace(
        f"{inputs.manifest_sha256}  manifest.json", f"{'0' * 64}  manifest.json"
    ))
    with pytest.raises(ValueError, match="SHA256SUMS does not identify this match manifest"):
        read_annotated_match(inputs.root, manifest_sha256=inputs.manifest_sha256)


def test_projects_digest_is_checked_against_the_bytes_used_for_scores(
    inputs: IngestFixture,
) -> None:
    old_hash = inputs.annotation_sha256
    path = inputs.layout.score_json
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=r"Match annotation SHA-256 mismatch"):
        read_scores(
            read_annotated_match(inputs.root, manifest_sha256=inputs.manifest_sha256),
            inputs.match_directory,
            inputs.resolver(),
            annotation_sha256=old_hash,
        )

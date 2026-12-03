"""Verify the image bundle and independent visual decisions before GT remapping."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.tennis_scene.player_identity.export import (
    GALLERY_FILE,
    LINKS_FILE,
    REGISTRY_FILE,
)
from src.tennis_scene.player_identity.meiji_benchmark import GROUND_TRUTH_SHA256
from src.tennis_scene.player_identity.meiji_tracking_inputs import (
    AUTO_LINK_INPUTS_FILE,
    COMPARISON_FILE,
)
from src.tennis_scene.player_identity.remap_tracking import VisualReview
from src.tennis_scene.player_identity_schema import validate_identity_digest
from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark_inputs import read_pinned_json

BUNDLE_FILE = "review_bundle.json"
REVIEW_METHOD = "independent_4view_visual_gt"
REVIEW_SCHEMA_VERSION = 2
_EVALUATION_OUTPUTS = {
    AUTO_LINK_INPUTS_FILE,
    COMPARISON_FILE,
    GALLERY_FILE,
    LINKS_FILE,
    REGISTRY_FILE,
}


@dataclass(frozen=True)
class VisualReviewInput:
    path: Path
    sha256: str
    bundle: Path
    bundle_sha256: str


def require_blind_review_workspace(work: Path) -> None:
    """Require a work area free of machine identity outputs and linked subtrees."""
    for entry in work.resolve(strict=True).rglob("*"):
        if entry.name in _EVALUATION_OUTPUTS:
            raise ValueError(
                f"Remove automatic-link and comparison outputs before preparing review: {entry.name}"
            )
        if entry.is_symlink():
            raise ValueError("Review work area must not contain symlinks")


def read_review_bundle(directory: Path, expected_sha256: str) -> dict[str, Any]:
    """Read a pinned, exact inventory of regular files intended for the reviewer."""
    validate_identity_digest(expected_sha256, location="review bundle SHA-256")
    directory = directory.resolve(strict=True)
    document: dict[str, Any] = read_pinned_json(
        directory / BUNDLE_FILE, expected_sha256
    )
    if (
        type(document.get("schema_version")) is not int
        or document["schema_version"] != 1
        or document.get("method") != REVIEW_METHOD
        or document.get("source_gt_sha256") != GROUND_TRUTH_SHA256
    ):
        raise ValueError("Invalid independent four-view review bundle")
    validate_identity_digest(
        document.get("tracking_sha256"), location="review bundle tracking"
    )
    files = document["files"]
    if not isinstance(files, dict) or BUNDLE_FILE in files:
        raise ValueError("Review bundle has an invalid file inventory")
    actual: set[str] = set()
    for path in directory.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("Review bundle must contain regular files and directories")
        if path.is_file():
            actual.add(path.relative_to(directory).as_posix())
    if actual != {*files, BUNDLE_FILE}:
        raise ValueError("Review bundle file inventory differs from its manifest")
    for name, expected in files.items():
        if dual_sha256(directory / name) != expected:
            raise ValueError(f"Review bundle file SHA-256 mismatch: {name}")
    return document


def _range(start: object, end: object) -> range:
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError("Visual review requires a nonempty half-open frame interval")
    return range(start, end)


def read_visual_review(
    review: VisualReviewInput,
    *,
    tracking_sha256: str,
    registry_ids: tuple[str, ...],
) -> dict[str, tuple[VisualReview, ...]]:
    """Verify fixed decisions and require a response to each requested frame."""
    validate_identity_digest(review.sha256, location="visual review SHA-256")
    document = read_pinned_json(review.path, review.sha256)
    bundle_document = read_review_bundle(review.bundle, review.bundle_sha256)
    if (
        document.get("schema_version") != REVIEW_SCHEMA_VERSION
        or document.get("method") != REVIEW_METHOD
        or document.get("bundle_sha256") != review.bundle_sha256
        or document.get("tracking_sha256") != tracking_sha256
        or bundle_document["tracking_sha256"] != tracking_sha256
    ):
        raise ValueError("Visual decisions do not match the pinned review bundle")
    required: dict[tuple[str, int], set[int]] = defaultdict(set)
    permitted: dict[tuple[str, int], set[int]] = defaultdict(set)
    for request in bundle_document["requests"]:
        key = request["clip_id"], request["player_track_id"]
        required[key].update(_range(request["start_frame"], request["end_frame"]))
        for start, end in request["reviewable_intervals"]:
            permitted[key].update(_range(start, end))

    decisions: dict[str, tuple[VisualReview, ...]] = {}
    covered: dict[tuple[str, int], set[int]] = defaultdict(set)
    for clip, items in document["clips"].items():
        records = tuple(VisualReview(**item) for item in items)
        for record in records:
            key = clip, record.player_track_id
            frames = set(_range(record.start_frame, record.end_frame))
            if (
                type(record.player_track_id) is not int
                or key not in permitted
                or not frames <= permitted[key]
                or frames & covered[key]
                or (
                    record.global_player_id is not None
                    and record.global_player_id not in registry_ids
                )
                or not isinstance(record.evidence, str)
                or not record.evidence.strip()
            ):
                raise ValueError(f"{clip}: invalid or overlapping visual decision")
            covered[key].update(frames)
        decisions[clip] = records
    if any(not frames <= covered[key] for key, frames in required.items()):
        raise ValueError(
            "Visual decisions must cover each requested frame, including holds"
        )
    return decisions

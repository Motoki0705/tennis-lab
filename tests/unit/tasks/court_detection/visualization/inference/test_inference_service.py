"""Checkpoint compatibility and inference contract for the Court UI backend."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from src.tasks.court_detection.visualization.inference.checkpoints import (
    COURT_TASK,
    CourtHeadSpec,
    describe_checkpoint,
    scan_checkpoints,
)
from src.tasks.court_detection.visualization.inference.metrics import (
    resize_probability_bilinear,
)
from src.tasks.court_detection.visualization.inference.service import (
    DetectionService,
    _compatibility_reason,
)
from src.tasks.court_detection.visualization.review.datasets import (
    DENSE_TARGET_SCHEMAS,
    CourtDatasetLayers,
)
from src.utils.schema.court import COURT_KP_NAMES, GROUND_COURT_KP_NAMES
from tests.support.tasks.court_detection.visualization.inference.inference_service_fixtures import (
    _info,
    _kp_bundle,
    _write_checkpoint,
)

pytestmark = pytest.mark.unit


def _heads(
    *,
    kp_channels: tuple[str, ...] = GROUND_COURT_KP_NAMES,
    seg_schema: str = DENSE_TARGET_SCHEMAS["seg"],
) -> tuple[CourtHeadSpec, ...]:
    return (
        CourtHeadSpec(
            kind="kp",
            schema="fixture_kp14",
            output_channels=len(kp_channels),
            channel_names=kp_channels,
        ),
        CourtHeadSpec(
            kind="seg",
            schema=seg_schema,
            output_channels=7,
            channel_names=tuple(f"class_{index}" for index in range(7)),
        ),
    )


def _layers() -> CourtDatasetLayers:
    return CourtDatasetLayers(
        keypoint_schema="fixture_kp14",
        keypoint_channel_names=GROUND_COURT_KP_NAMES,
        dense_schemas=DENSE_TARGET_SCHEMAS,
    )


def test_compatibility_requires_matching_channel_and_dense_schemas() -> None:
    assert _compatibility_reason(_info(_heads()), _layers()) is None

    legacy_seg = _info(_heads(seg_schema="court_cell_segmentation_v1"))
    reason = _compatibility_reason(legacy_seg, _layers())
    assert reason is not None and "supervision schema が異なります" in reason

    other_channels = _info(
        _heads(kp_channels=COURT_KP_NAMES[:7]),
    )
    reason = _compatibility_reason(other_channels, _layers())
    assert reason is not None and "channel semantics が異なります" in reason

    assert _compatibility_reason(replace(_info(()), heads=()), _layers()) is not None


def test_synthetic_v1_scene_is_excluded_from_checkpoint_comparison() -> None:
    """A v1 all-courts scene has different KP semantics and must be excluded."""
    from src.tasks.court_detection.visualization.review.datasets import (
        layer_identity,
    )

    identity = layer_identity(
        source_kind="synthetic_court",
        published_schema="canonical_court_dataset_v1",
    )
    reason = _compatibility_reason(_info(_heads()), identity)

    assert len(identity.keypoint_channel_names) == 7
    assert reason is not None and "channel semantics が異なります" in reason


def test_scan_skips_symlinked_checkpoints(tmp_path: Path) -> None:
    output_root = tmp_path / "outputs" / COURT_TASK
    checkpoint = output_root / "run" / "checkpoints" / "epoch.ckpt"
    checkpoint.parent.mkdir(parents=True)
    _write_checkpoint(checkpoint, bundle=_kp_bundle())
    checkpoint.with_name("best.ckpt").symlink_to(checkpoint.name)

    scanned = scan_checkpoints(output_root, tmp_path / "ckpt" / COURT_TASK)

    assert [item.id for item in scanned] == ["run/checkpoints/epoch.ckpt"]


def test_checkpoint_ids_cannot_escape_the_configured_roots(tmp_path: Path) -> None:
    from src.tasks.court_detection.visualization.inference.checkpoints import (
        resolve_checkpoint_path,
    )

    output_root = tmp_path / "outputs" / COURT_TASK
    checkpoint_root = tmp_path / "ckpt" / COURT_TASK
    checkpoint_root.mkdir(parents=True)
    outside = tmp_path / "outside.ckpt"
    _write_checkpoint(outside, bundle=_kp_bundle())
    (checkpoint_root / "linked.ckpt").symlink_to(outside)
    (checkpoint_root / "link-dir").symlink_to(tmp_path, target_is_directory=True)

    with pytest.raises(ValueError, match="絶対 path"):
        resolve_checkpoint_path(checkpoint_root, str(outside))
    with pytest.raises(ValueError, match="安全な相対 path"):
        resolve_checkpoint_path(checkpoint_root, "../outside.ckpt")
    with pytest.raises(ValueError, match="許可 root の外"):
        resolve_checkpoint_path(checkpoint_root, "link-dir/outside.ckpt")
    # A symlink whose target escapes the root is refused as an escape, and a
    # symlink that stays inside the root is never executed directly.
    with pytest.raises(ValueError, match="許可 root の外"):
        resolve_checkpoint_path(checkpoint_root, "linked.ckpt")
    _write_checkpoint(checkpoint_root / "inside.ckpt", bundle=_kp_bundle())
    (checkpoint_root / "inside-link.ckpt").symlink_to("inside.ckpt")
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint_path(checkpoint_root, "inside-link.ckpt")
    assert all(
        item.id.startswith("ckpt/")
        for item in scan_checkpoints(output_root, checkpoint_root)
    )


def test_unreadable_body_is_unusable_even_with_a_complete_sidecar(
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "outputs" / COURT_TASK
    checkpoint = output_root / "run" / "checkpoints" / "corrupt.ckpt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"not a pickle")
    (checkpoint.parent / "hparams.yaml").write_text(
        "config:\n"
        "  data:\n"
        "    source:\n"
        "      kind: synthetic_court\n"
        "      schema: v3\n"
        "  model:\n"
        "    name: court_hierarchical\n",
        encoding="utf-8",
    )

    described = describe_checkpoint(
        output_root, tmp_path / "ckpt" / COURT_TASK, "run/checkpoints/corrupt.ckpt"
    )

    assert described.supported is False
    assert described.reason is not None and "使用できません" in described.reason
    assert described.heads == ()


def test_schema_mismatch_message_is_explicit(review_project: Path) -> None:
    service = DetectionService(project_root=review_project)
    entry = service.datasets.entry("tennis_court_detector/val")
    info = _info(_heads(seg_schema="court_cell_segmentation_v1"))

    with pytest.raises(ValueError, match="supervision schema が異なります"):
        service._require_compatible(info, entry)  # noqa: SLF001


def test_resize_helper_preserves_requested_grid() -> None:
    resized = resize_probability_bilinear(torch.zeros(2, 2).numpy(), (4, 6))

    assert resized.shape == (4, 6)

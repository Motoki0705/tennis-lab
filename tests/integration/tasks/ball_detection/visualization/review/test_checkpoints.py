from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from src.tasks.ball_detection.visualization.review.checkpoints import (
    checkpoint_roots,
    scan_checkpoints,
)
from tests.unit.tasks.ball_detection.visualization.conftest import (
    make_tiny_checkpoint as make_tiny_checkpoint,
)


def test_scan_checkpoints_prefixes_curated_root(
    tmp_path: Path, make_tiny_checkpoint: Callable[..., Path]
) -> None:
    output_root = tmp_path / "outputs"
    checkpoint_root = tmp_path / "ckpt"
    make_tiny_checkpoint(output_root / "run-local.ckpt")
    make_tiny_checkpoint(checkpoint_root / "ball_detection" / "run-i618.ckpt")

    roots = checkpoint_roots(output_root, checkpoint_root / "ball_detection")
    assert roots[0] == (output_root, "")
    assert roots[1][1] == "ckpt/ball_detection/"

    infos = scan_checkpoints(roots)
    ids = [info.id for info in infos]
    assert ids == ["ckpt/ball_detection/run-i618.ckpt", "run-local.ckpt"]
    assert all(info.usable for info in infos)


def test_scan_checkpoints_does_not_duplicate_nested_roots(
    tmp_path: Path, make_tiny_checkpoint: Callable[..., Path]
) -> None:
    outputs = tmp_path / "outputs" / "ball_detection"
    make_tiny_checkpoint(outputs / "run-local.ckpt")
    roots = checkpoint_roots(tmp_path / "outputs", outputs)
    # The curated root is nested inside the outputs root; it is added once, with
    # a prefix, and the same file is never described twice.
    assert [root for root, _ in roots] == [
        tmp_path / "outputs",
        tmp_path / "outputs" / "ball_detection",
    ]
    # The primary root's recursive scan reaches the nested file first, so the id
    # carries the nested relative path and the file is described exactly once.
    assert [info.id for info in scan_checkpoints(roots)] == [
        "ball_detection/run-local.ckpt"
    ]


def test_scan_checkpoints_deduplicates_identical_ids(
    tmp_path: Path, make_tiny_checkpoint: Callable[..., Path]
) -> None:
    first = tmp_path / "a"
    second = tmp_path / "b"
    make_tiny_checkpoint(first / "run.ckpt")
    make_tiny_checkpoint(second / "run.ckpt")
    infos = scan_checkpoints(((first, ""), (second, "")))
    ids = sorted(info.id for info in infos)
    assert ids == ["a/run.ckpt", "b/run.ckpt"]

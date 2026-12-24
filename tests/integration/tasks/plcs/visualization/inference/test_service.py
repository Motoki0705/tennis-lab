from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from src.tasks.plcs.visualization.inference.service import (
    InferenceService,
    SceneCatalogError,
    _position_target_warnings,
)
from src.tasks.plcs.visualization.review.dataset_service import PLCSDatasetReviewService
from tests.support.tasks.plcs.visualization.inference.service_fixtures import (
    _make_service,
)
from tests.support.tasks.plcs_inspection import dataset as dataset


def test_scenes_listing_filters_and_limits(tmp_path: Path) -> None:
    service, _ = _make_service(tmp_path)
    listing = service.scenes("single_object", split="val")
    assert listing["total"] == 3
    assert listing["returned"] == 3
    assert listing["scenes"][0]["id"] == "scene_000000"
    filtered = service.scenes("single_object", split="val", query="000002")
    assert [item["id"] for item in filtered["scenes"]] == ["scene_000002"]
    limited = service.scenes("single_object", split="val", limit=2)
    assert limited["returned"] == 2
    with pytest.raises(SceneCatalogError):
        service.scenes("single_object", split="val", limit=0)
    with pytest.raises(SceneCatalogError):
        service.scenes("does_not_exist")


def test_predictor_root_and_revision_follow_selected_checkpoint(tmp_path: Path) -> None:
    original, checkpoint_root = _make_service(tmp_path)
    extra = tmp_path / "ckpt" / "plcs"
    extra.mkdir(parents=True)
    checkpoint = extra / "model.ckpt"
    checkpoint.write_bytes(b"model")
    service = InferenceService(
        data_root=original.data_root,
        checkpoint_root=checkpoint_root,
        checkpoint_roots=[extra],
        device="cpu",
    )
    assert service._checkpoint_resolver(checkpoint).roots.checkpoint_root == extra
    with pytest.raises(SceneCatalogError, match="outside"):
        service._checkpoint_resolver(tmp_path / "elsewhere.ckpt")
    first = service._predictor_key("single", checkpoint, "cpu")
    stat = checkpoint.stat()
    os.utime(checkpoint, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert first != service._predictor_key("single", checkpoint, "cpu")


def test_scene_or_checkpoint_without_a_position_target_is_named_to_the_viewer(
    tmp_path: Path, dataset: tuple[Path, PLCSDatasetReviewService]
) -> None:
    root, _ = dataset
    checkpoint_root = tmp_path / "outputs"
    checkpoint_root.mkdir()
    service = InferenceService(
        data_root=root.parent, checkpoint_root=checkpoint_root, device="cpu"
    )
    preview = service.scene_preview("single_object", "scene_000001")
    assert preview.header["warnings"] == []

    meta_path = root / "scenes/scene_000001/meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("position_target")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    (warning,) = service.scene_preview("single_object", "scene_000001").header["warnings"]
    assert "シーン" in warning
    (warning,) = _position_target_warnings(
        {"position_target": "smpl_pelvis_joint"}, predicts_pelvis=False
    )
    assert "チェックポイント" in warning

"""Unit tests for PLCS inference-UI checkpoint discovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.tasks.plcs.visualization.inference.checkpoints import (
    OBJECTNESS_SINGLE,
    allowed_scene_families,
    describe_checkpoint,
    resolve_checkpoint,
    resolve_checkpoint_path,
    scan_checkpoints,
)
from tests.support.tasks.plcs.visualization.inference.checkpoints_fixtures import (
    _config,
)


def _write_sidecar(checkpoint: Path, config: dict[str, object]) -> None:
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"")
    checkpoints_dir = checkpoint.parent
    log_dir = checkpoints_dir.parent
    (log_dir / "hparams.yaml").write_text(
        yaml.safe_dump({"config": config}), encoding="utf-8"
    )


def test_allowed_families_follow_selector_and_object_count() -> None:
    assert allowed_scene_families("plcs_multiview_axial", "physical_v1") == (
        "single_object",
    )
    assert (
        allowed_scene_families("plcs_multiview_axial_reference", "camera_view_v2") == ()
    )
    assert allowed_scene_families("plcs_track_query", "physical_v1") == ()
    assert allowed_scene_families("unknown_model", "physical_v1") == ()


def test_sidecar_metadata_narrows_families_without_reading_weights(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "run_a" / "logs" / "version_0" / "checkpoints" / "best.ckpt"
    _write_sidecar(
        checkpoint,
        _config(
            model_name="plcs_multiview_axial",
            selector="physical_v1",
            input_profile="multiview",
            scene_dir="plcs/single_object",
            max_views=4,
            max_seq_len=256,
        ),
    )
    info = describe_checkpoint(tmp_path, "run_a/logs/version_0/checkpoints/best.ckpt")
    assert info.supported
    assert info.metadata_source == "hparams_yaml"
    assert info.model_name == "plcs_multiview_axial"
    assert info.selector == "physical_v1"
    assert info.objects == OBJECTNESS_SINGLE
    assert not info.reference
    assert info.max_views == 4
    assert info.max_seq_len == 256
    assert info.families == ("single_object",)
    assert info.trained_scene_dir == "plcs/single_object"
    assert info.id == "run_a/logs/version_0/checkpoints/best.ckpt"


def test_scan_returns_every_checkpoint_sorted(tmp_path: Path) -> None:
    for name in ("zeta", "alpha"):
        _write_sidecar(
            tmp_path / name / "logs" / "version_0" / "checkpoints" / "best.ckpt",
            _config(
                model_name="plcs_multiview_axial",
                selector="physical_v1",
                input_profile="multiview",
                scene_dir="plcs/single_object",
            ),
        )
    items = scan_checkpoints(tmp_path)
    assert [item.relative for item in items] == [
        "alpha/logs/version_0/checkpoints/best.ckpt",
        "zeta/logs/version_0/checkpoints/best.ckpt",
    ]
    assert all(item.supported for item in items)


def test_resolve_checkpoint_path_rejects_non_checkpoints(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint_path(tmp_path, "missing.ckpt")
    plain = tmp_path / "not_a_checkpoint.txt"
    plain.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="must end with"):
        resolve_checkpoint_path(tmp_path, plain)


def test_checkpoint_payload_is_json_serializable(tmp_path: Path) -> None:
    checkpoint = tmp_path / "run_f" / "logs" / "version_0" / "checkpoints" / "f.ckpt"
    _write_sidecar(
        checkpoint,
        _config(
            model_name="plcs_multiview_axial",
            selector="physical_v1",
            input_profile="multiview",
            scene_dir="plcs/single_object",
        ),
    )
    info = describe_checkpoint(tmp_path, "run_f/logs/version_0/checkpoints/f.ckpt")
    document = json.loads(json.dumps(info.to_dict()))
    assert document["model_name"] == "plcs_multiview_axial"
    assert document["families"] == ["single_object"]


def test_extra_checkpoint_root_is_prefixed_and_describable(tmp_path: Path) -> None:
    primary = tmp_path / "outputs" / "plcs"
    primary.mkdir(parents=True)
    extra = tmp_path / "ckpt" / "plcs"
    _write_sidecar(
        extra / "axial" / "logs" / "version_0" / "checkpoints" / "best.ckpt",
        _config(
            model_name="plcs_multiview_axial",
            selector="physical_v1",
            input_profile="multiview",
            scene_dir="plcs/single_object",
        ),
    )
    items = scan_checkpoints(primary, extra_roots=[extra])
    assert [item.id for item in items] == [
        "ckpt/plcs/axial/logs/version_0/checkpoints/best.ckpt"
    ]
    info = describe_checkpoint(
        primary,
        "ckpt/plcs/axial/logs/version_0/checkpoints/best.ckpt",
        extra_roots=[extra],
    )
    assert info.supported
    assert info.families == ("single_object",)
    owning_root, path = resolve_checkpoint(
        primary,
        "ckpt/plcs/axial/logs/version_0/checkpoints/best.ckpt",
        extra_roots=[extra],
    )
    assert owning_root == extra.resolve()
    assert (
        path
        == (
            extra / "axial" / "logs" / "version_0" / "checkpoints" / "best.ckpt"
        ).resolve()
    )

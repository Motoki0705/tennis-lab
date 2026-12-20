from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from src.tasks.plcs.visualization.inference.checkpoints import (
    describe_checkpoint,
    load_checkpoint_config,
)
from tests.support.tasks.plcs.visualization.inference.checkpoints_fixtures import (
    _config,
)


def test_archive_fallback_reads_saved_config(tmp_path: Path) -> None:
    checkpoint = tmp_path / "run_d" / "checkpoints" / "d.ckpt"
    checkpoint.parent.mkdir(parents=True)
    config = _config(
        model_name="plcs_multiview_axial",
        selector="physical_v1",
        input_profile="multiview",
        scene_dir="plcs/single_object",
        max_views=4,
        max_seq_len=256,
    )
    torch.save(
        {
            "hyper_parameters": {"config": config},
            "court_keypoints": {"selector": "physical_v1"},
            "state_dict": {"w": torch.zeros(2)},
        },
        checkpoint,
    )
    info = describe_checkpoint(tmp_path, "run_d/checkpoints/d.ckpt")
    assert info.metadata_source == "checkpoint"
    assert info.supported
    assert not info.reference
    assert info.model_name == "plcs_multiview_axial"
    assert info.families == ("single_object",)


def test_checkpoint_body_is_canonical_over_a_stale_sidecar(tmp_path: Path) -> None:
    checkpoint = tmp_path / "run_g" / "checkpoints" / "g.ckpt"
    checkpoint.parent.mkdir(parents=True)
    body = _config(
        model_name="plcs_multiview_axial",
        selector="physical_v1",
        input_profile="multiview",
        scene_dir="plcs/single_object",
    )
    torch.save(
        {"hyper_parameters": {"config": body}, "state_dict": {"w": torch.zeros(1)}},
        checkpoint,
    )
    # A stale neighbour that disagrees on the model name must not be trusted.
    (checkpoint.parent / "hparams.yaml").write_text(
        yaml.safe_dump(
            {
                "config": _config(
                    model_name="plcs_track_query",
                    selector="physical_v1",
                    input_profile="multiview",
                    scene_dir="plcs/single_object",
                )
            }
        ),
        encoding="utf-8",
    )
    info = describe_checkpoint(tmp_path, "run_g/checkpoints/g.ckpt")
    assert not info.supported
    assert info.unsupported_reason is not None
    assert "一致しません" in info.unsupported_reason


def test_matching_sidecar_keeps_checkpoint_as_the_metadata_source(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "run_h" / "checkpoints" / "h.ckpt"
    checkpoint.parent.mkdir(parents=True)
    config = _config(
        model_name="plcs_multiview_axial",
        selector="physical_v1",
        input_profile="multiview",
        scene_dir="plcs/single_object",
        max_views=4,
        max_seq_len=256,
    )
    torch.save(
        {"hyper_parameters": {"config": config}, "state_dict": {"w": torch.zeros(1)}},
        checkpoint,
    )
    (checkpoint.parent / "hparams.yaml").write_text(
        yaml.safe_dump({"config": config}), encoding="utf-8"
    )
    info = describe_checkpoint(tmp_path, "run_h/checkpoints/h.ckpt")
    assert info.supported
    assert info.metadata_source == "checkpoint"


def test_load_checkpoint_config_rejects_a_contradicted_sidecar(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "run_i" / "checkpoints" / "i.ckpt"
    checkpoint.parent.mkdir(parents=True)
    body = _config(
        model_name="plcs_track_query",
        selector="physical_v1",
        input_profile="multiview",
        scene_dir="plcs/multi_object",
    )
    torch.save(
        {"hyper_parameters": {"config": body}, "state_dict": {"w": torch.zeros(1)}},
        checkpoint,
    )
    (checkpoint.parent / "hparams.yaml").write_text(
        yaml.safe_dump(
            {
                "config": _config(
                    model_name="plcs_track_query_reference",
                    selector="physical_v1",
                    input_profile="multiview",
                    scene_dir="plcs/multi_object_physical_v1",
                )
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="一致しません"):
        load_checkpoint_config(tmp_path, "run_i/checkpoints/i.ckpt")

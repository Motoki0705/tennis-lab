from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from src.tasks.plcs.data.datamodule import PLCSDataModule
from src.tasks.plcs.data.dataset import collate_plcs_batch
from src.tasks.plcs.geometry import (
    CAMERA_FEATURE_DIM,
)
from tests.support.tasks.plcs.data.monocular_dataset_fixtures import (
    _compose_monocular_config,
    _write_mixed_synthetic_dataset,
)


def test_monocular_datamodule_collation_and_padding_invariants(tmp_path: Path) -> None:
    _write_mixed_synthetic_dataset(tmp_path)
    cfg = _compose_monocular_config(tmp_path)
    dm = PLCSDataModule(cfg)
    dm.setup("fit")
    batch = next(iter(dm.val_dataloader()))

    # Batch has B=2, N=1, T=max_T
    bsz, n_views, max_t = batch["padding_mask"].shape
    assert (bsz, n_views) == (2, 1)
    assert batch["bbx_xys"].shape == (2, 1, max_t, 3)
    assert batch["kp2d_norm"].shape == (2, 1, max_t, 17, 3)
    assert batch["cliffcam"].shape == (2, 1, max_t, 3)
    assert batch["cam_feat"].shape == (2, 1, max_t, CAMERA_FEATURE_DIM)

    # Create variable-length pair explicitly and verify padded frames are strictly zero/False.
    assert dm.val_dataset is not None
    s0: dict[str, Any] = dm.val_dataset[0]
    s1: dict[str, Any] = dm.val_dataset[1]
    # Truncate s0 to 8 frames to force sequence padding against s1.
    for key in (
        "human_kp",
        "court_kp",
        "human_vis",
        "court_vis",
        "padding_mask",
        "human_kp_target",
        "human_vis_target",
        "bbx_xys",
        "frame_observed",
        "kp2d_norm",
        "cliffcam",
        "cam_feat",
    ):
        s0[key] = s0[key][:, :8]
    for key in ("position", "rotation", "human_kp_3d"):
        s0[key] = s0[key][:8]

    padded = collate_plcs_batch([s0, s1])
    pad_mask_0 = padded["padding_mask"][0, 0]
    assert not pad_mask_0[:8].any()
    assert pad_mask_0[8:].all()
    assert not padded["frame_observed"][0, 0, 8:].any()
    torch.testing.assert_close(
        padded["bbx_xys"][0, 0, 8:], torch.zeros_like(padded["bbx_xys"][0, 0, 8:])
    )
    torch.testing.assert_close(
        padded["kp2d_norm"][0, 0, 8:], torch.zeros_like(padded["kp2d_norm"][0, 0, 8:])
    )
    torch.testing.assert_close(
        padded["cliffcam"][0, 0, 8:], torch.zeros_like(padded["cliffcam"][0, 0, 8:])
    )
    torch.testing.assert_close(
        padded["cam_feat"][0, 0, 8:], torch.zeros_like(padded["cam_feat"][0, 0, 8:])
    )

    # Partial monocular fields must be rejected loudly.
    broken = dict(s0)
    del broken["cliffcam"]
    with pytest.raises(ValueError, match="complete group"):
        collate_plcs_batch([broken])

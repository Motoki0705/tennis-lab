"""Tests for the DINOv3 token annotation contract."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tasks.slcs.data.dino_tokens import (
    DinoTokenSpec,
    _validate_token_arrays,
    sample_frame_indices,
)
from src.tennis_scene.generate_dataset.manifest import (
    DatasetManifestError,
)


def test_spec_grid_and_validation() -> None:
    spec = DinoTokenSpec(
        backbone="b",
        patch_size=16,
        image_height=48,
        image_width=64,
        embed_dim=8,
        frame_stride=10,
    )
    assert (spec.grid_h, spec.grid_w, spec.num_tokens) == (3, 4, 12)
    with pytest.raises(DatasetManifestError, match="divisible"):
        DinoTokenSpec(
            backbone="b",
            patch_size=16,
            image_height=50,
            image_width=64,
            embed_dim=8,
            frame_stride=10,
        )


def test_sample_frame_indices_includes_last_frame() -> None:
    assert sample_frame_indices(37, 10).tolist() == [0, 10, 20, 30, 36]
    assert sample_frame_indices(31, 10).tolist() == [0, 10, 20, 30]
    assert sample_frame_indices(1, 10).tolist() == [0]


@pytest.mark.parametrize(
    ("indices", "message"),
    [
        ((0, 5, 5), "strictly increasing"),
        ((0, 10, 21), "outside clip frames"),
        ((0, 9, 20), "configured sampling"),
    ],
)
def test_invalid_frame_grid_is_rejected_in_memory(
    indices: tuple[int, ...], message: str
) -> None:
    spec = DinoTokenSpec(
        backbone="b", patch_size=16, image_height=16, image_width=16, embed_dim=2, frame_stride=10
    )
    tokens: NDArray[np.float16] = np.zeros((3, 1, 2), dtype=np.float16)
    with pytest.raises(DatasetManifestError, match=message):
        _validate_token_arrays(
            tokens, np.asarray(indices, dtype=np.int64), spec=spec, num_frames=21, context="cam0"
        )

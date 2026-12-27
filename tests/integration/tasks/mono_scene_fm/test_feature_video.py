"""The processor and RGB decoder must agree even when timestamp text collides."""

import os
from pathlib import Path

import pytest
import torch

from src.tasks.mono_scene_fm.features.inputs import (
    VideoInputs,
    encode,
    processor_from_cache,
    token_info,
)
from src.utils.paths import PROJECT_ROOT


@pytest.mark.local_data
def test_clip_057_pts_last_pair_and_native_chat() -> None:
    pytest.importorskip("transformers", minversion="5.27.1")
    processor = processor_from_cache(Path(os.environ["HF_HUB_CACHE"]))
    data = VideoInputs(PROJECT_ROOT / "data")
    row = next(
        r for r in data.rows if r["clip"] == "clip_057" and r["camera"] == "cam0"
    )
    table = data.read(row)
    rgb = data.decode(row, table)
    assert rgb.shape == (143, 448, 768, 3)
    seven = encode(processor, rgb[:7])
    eight = encode(processor, rgb[:8])
    assert (
        token_info(seven)
        == token_info(eight)
        == dict(
            video_grid_thw=[[4, 28, 48]],
            video_tokens=1344,
            tokens=1396,
            input_ids_sha256="3425749a3c89a2772f8a758f81d2a4b9f27c35446a60023e0c5d20d4f417444e",
        )
    )
    # Packed 16 x 16 pixels are channel, then time, then spatial.
    last = seven["pixel_values_videos"][-1344:].reshape(-1, 3, 2, 16, 16)
    assert torch.equal(last[:, :, 0], last[:, :, 1])
    assert not torch.equal(seven["pixel_values_videos"], eight["pixel_values_videos"])
    assert token_info(encode(processor, rgb))["tokens"] == 24788
    table["pts"][0] += 1
    with pytest.raises(ValueError, match="PTS mismatch"):
        data.decode(row, table)

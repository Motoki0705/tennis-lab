"""RGB order and fixed FP32 preprocessing."""

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from src.tasks.ball_detection.preprocessing import RGBToMDD


@pytest.mark.parametrize("a,b", [(.2, .15), (.27, -.05)])
def test_native_mdd_matches_old_numpy_bgr_and_stays_fp32_under_autocast(a: float, b: float) -> None:
    torch.set_num_threads(2)
    bgr = np.random.default_rng(12).integers(0, 256, (32, 16, 17, 3), dtype=np.uint8)
    rgb = torch.from_numpy(bgr[..., ::-1].transpose(0, 3, 1, 2).copy())[None]
    image = bgr.astype(np.float32) / 255
    gray = .114 * image[..., 0] + .587 * image[..., 1] + .299 * image[..., 2]
    transform = RGBToMDD(a, b)
    diff = np.diff(gray, axis=0)
    expected: NDArray[np.float32] = np.zeros((1, 2, 32, 16, 17), np.float32)
    for channel, delta in enumerate((diff, -diff)):
        logits = np.clip((np.maximum(delta, 0) - transform.offset) * transform.gain, -80, 80)
        expected[0, channel, 1:] = 1 / (1 + np.exp(-logits))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = transform(rgb)
    assert actual.dtype == torch.float32 and not actual[:, :, 0].any()
    torch.testing.assert_close(actual, torch.from_numpy(expected), rtol=2e-6, atol=2e-7)
    assert not torch.allclose(actual, transform(rgb.flip(2)))
    assert list(transform.parameters()) == []


@pytest.mark.parametrize("violation", ["dtype", "layout", "legacy_mdd"])
def test_native_input_contract_rejects_ambiguous_inputs(violation: str) -> None:
    transform = RGBToMDD()
    rgb = torch.zeros(1, 32, 3, 16, 16, dtype=torch.uint8)
    with pytest.raises(ValueError):
        if violation == "dtype":
            transform(rgb.float())
        elif violation == "layout":
            transform(rgb.transpose(1, 2))
        else:
            transform(torch.zeros(1, 2, 32, 16, 16))

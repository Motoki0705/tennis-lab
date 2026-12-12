"""Versioned RGB+MDD input for explicitly sized temporal models."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from .mdd import RGBToMDD


class RGBToRGBMDD(RGBToMDD):
    """The same sampled, augmented RGB supplies appearance and fixed FP32 motion."""

    def __init__(self, a: float = .2, b: float = .15, *, frames: int) -> None:
        super().__init__(a, b)
        if type(frames) is not int or frames < 1:
            raise ValueError("RGB+MDD frames must be a positive integer")
        self.frames = frames

    def input_contract(self) -> dict[str, Any]:
        return dict(
            schema="rgb_uint8_native_rgb_mdd.v1",
            layout="B,T,3,H,W",
            color_order="RGB",
            dtype="uint8",
            value_range=[0, 255],
            computation_dtype="float32",
            normalization="divide_255",
            luminance="0.114*B + 0.587*G + 0.299*R",
            first_mdd_frame="zero",
            mdd_a=self.a,
            mdd_b=self.b,
            frames=self.frames,
            encoder_layout="B,5,T,H,W",
            encoder_channels=["R", "G", "B", "MDD_positive", "MDD_negative"],
            encoder_value_range=[0, 1],
            rgb_normalization="divide_255_only",
            temporal_difference="adjacent_sampled_frames",
            spatial_alignment="same_augmented_rgb_as_gt",
        )

    def forward(self, rgb: Tensor) -> Tensor:
        mdd = super().forward(rgb)
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            pixels = rgb.to(torch.float32).transpose(1, 2) / 255
            return torch.cat((pixels, mdd), dim=1)


def rgb_mdd_working_bytes(frames: int, height: int, width: int) -> int:
    """Peak FP32 RGB+MDD storage for one window, including the encoder input."""
    # cat holds 3 RGB planes, 2 MDD planes and the 5-plane output. The
    # luminance path peaks at 3 RGB + 1 gray + 2 output + up to 4 difference
    # or arithmetic planes per temporal position, within the same bound.
    return frames * height * width * 10 * 4


def input_transform_from_contract(contract: dict[str, Any], *, input_channels: int, frames: int) -> RGBToRGBMDD:
    """Reject mismatched normalization, channel order, time semantics and topology."""
    if not isinstance(contract, dict) or "mdd_a" not in contract or "mdd_b" not in contract:
        raise ValueError("Missing explicit RGB/MDD input contract")
    if type(input_channels) is not int or input_channels != 5:
        raise ValueError("RGB/MDD input contract requires five channels")
    transform = RGBToRGBMDD(a=contract["mdd_a"], b=contract["mdd_b"], frames=frames)
    if contract != transform.input_contract():
        raise ValueError("RGB/MDD input contract mismatch with configured input channels")
    return transform

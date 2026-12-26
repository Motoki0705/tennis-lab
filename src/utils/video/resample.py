"""Draw the pictures of a video anew, from chosen positions in the stored pictures.

The work is done on the stored brightness and colour samples (YUV 4:2:0 with 8 bits), so
the range and the colour tags of the camera stay valid. Pictures in the memory of the GPU
do not leave it. Both devices follow the same table of positions and the same cubic kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
from av.video.frame import CudaContext, VideoFrame
from av.video.reformatter import ColorRange
from numpy.typing import NDArray

from src.utils.video.gpu import GpuVideoMemoryTaken

if TYPE_CHECKING:  # takes seconds, so only a video that needs it waits for it
    import torch

# NVENC reads the brightness and the colour from one block of memory with aligned rows.
_ROW_BYTES = 256


@dataclass(frozen=True)
class Resampling:
    """``positions`` [height, width, 2] is the stored pixel (x, y) that each new pixel shows.

    Whole numbers are centres of pixels. What lies outside the stored picture is black.
    """

    positions: NDArray[np.float32]

    def __post_init__(self) -> None:
        shape = self.positions.shape
        if len(shape) != 3 or shape[2] != 2 or shape[0] % 2 or shape[1] % 2:
            raise ValueError(f"positions must be [even, even, 2], got {shape}")
        if not np.isfinite(self.positions).all():
            raise ValueError("Every new pixel needs a position")

    @property
    def size(self) -> tuple[int, int]:
        """Width and height of the new pictures."""
        height, width = self.positions.shape[:2]
        return width, height

    def colour_positions(self) -> NDArray[np.float32]:
        """The same for the colour samples, of which each stands for four pixels.

        H.264 has them on every second column and halfway between two rows.
        """
        width, height = self.size
        pairs = self.positions[:, ::2].reshape(height // 2, 2, width // 2, 2)
        found: NDArray[np.float32] = pairs.mean(axis=1) / 2 - np.array([0, 0.25], np.float32)
        return found


def _black(frame: VideoFrame) -> int:
    full = frame.color_range == ColorRange.JPEG or frame.format.name.startswith("yuvj")
    return 0 if full else 16


def _tagged(new: VideoFrame, old: VideoFrame) -> VideoFrame:
    for tag in ("colorspace", "color_range", "color_primaries", "color_trc"):
        setattr(new, tag, getattr(old, tag))
    return new


class CpuResampler:
    """Draws decoded pictures in the memory of the computer."""

    def __init__(self, resampling: Resampling) -> None:
        self._tables = [
            cv2.split(table)
            for table in (resampling.positions, resampling.colour_positions())
        ]

    def __call__(self, frame: VideoFrame) -> VideoFrame:
        planes = []
        for index, plane in enumerate(frame.planes):
            x, y = self._tables[min(index, 1)]
            black = 128 if index else _black(frame)
            planes.append(
                cv2.remap(
                    np.from_dlpack(plane).astype(np.uint8, copy=False),
                    x,
                    y,
                    cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(black, black),
                )
            )
        return _tagged(VideoFrame.from_dlpack(tuple(planes), frame.format.name), frame)


class GpuResampler:
    """Draws decoded pictures in the memory of the GPU, for one video.

    The decoder has to reach the GPU before torch does, as it is in a process that only
    writes videos. FFmpeg refuses the GPU to a process where torch was first.
    """

    def __init__(self, resampling: Resampling) -> None:
        self._resampling = resampling
        self._context = CudaContext()
        self._grids: list[torch.Tensor] = []

    def _load_grids(self, frame: VideoFrame) -> None:
        """Put the positions on the GPU, counted from -1 to 1 across the stored picture."""
        import torch

        for table, part in (
            (self._resampling.positions, 1),
            (self._resampling.colour_positions(), 2),
        ):
            size = (frame.width // part - 1, frame.height // part - 1)
            last = np.array(size, np.float32)
            self._grids.append(torch.from_numpy(table * 2 / last - 1)[None].cuda())

    def _draw(self, plane: torch.Tensor, index: int, black: int) -> torch.Tensor:
        """The new samples [height, width, channels] of a stored plane."""
        import torch

        height, width = plane.shape[:2]
        stored = plane.reshape(height, width, -1).permute(2, 0, 1)[None].float() - black
        drawn = torch.nn.functional.grid_sample(
            stored,
            self._grids[index],
            mode="bicubic",
            padding_mode="zeros",
            align_corners=True,
        )
        return (drawn[0].permute(1, 2, 0) + black).round_().clamp_(0, 255)

    def __call__(self, frame: VideoFrame) -> VideoFrame:
        import torch

        width, height = self._resampling.size
        row = -(-width // _ROW_BYTES) * _ROW_BYTES
        try:
            with torch.inference_mode():
                if not self._grids:
                    self._load_grids(frame)
                memory = torch.empty((height * 3 // 2, row), dtype=torch.uint8, device="cuda")
                luma = memory[:height, :width]
                colour = memory[height:, :width].unflatten(1, (width // 2, 2))
                for index, new in enumerate((luma[..., None], colour)):
                    # torch asks for a stream, and PyAV takes no such wish. Both use the
                    # default stream, which runs the decoder and this one after the other.
                    stored = torch.from_dlpack(frame.planes[index].__dlpack__())
                    new.copy_(self._draw(stored, index, 128 if index else _black(frame)))
                # The decoder may write to the stored picture again once it is let go.
                torch.cuda.current_stream().synchronize()
        except torch.OutOfMemoryError as error:
            raise GpuVideoMemoryTaken(
                "GPU の空きメモリが、画像を描き直すには足りません"
            ) from error
        planes = (luma.__dlpack__(), colour.__dlpack__())
        return _tagged(VideoFrame.from_dlpack(planes, "nv12", cuda_context=self._context), frame)


__all__ = ["CpuResampler", "GpuResampler", "Resampling"]

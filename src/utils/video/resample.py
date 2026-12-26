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

from src.utils.video.gpu import GpuVideoMemoryTaken, GpuVideoUnavailable

if TYPE_CHECKING:  # takes seconds, so only a video that needs it waits for it
    import torch

# NVENC reads the brightness and the colour from one block of memory with aligned rows.
_ROW_BYTES = 256


@dataclass(frozen=True)
class Resampling:
    """``positions`` [height, width, 2] is the stored pixel (x, y) that each new pixel shows.

    Whole numbers are centres of pixels, so the stored picture reaches from -0.5 to half a
    pixel beyond the last centre. What lies outside is black, and does not shine through
    to the inside: the pixels at the edge are repeated for the cubic kernel.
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

    def outside(self, width: int, height: int) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
        """The new brightness and colour samples that a stored picture of this size lacks."""
        low = np.float32(-0.5)
        high = np.array([width, height], np.float32) - 0.5
        bright = ((self.positions < low) | (self.positions > high)).any(axis=-1)
        # The same edges in the numbers of :meth:`colour_positions`.
        shift = np.array([0, 0.25], np.float32)
        places = self.colour_positions()
        colour = ((places < low / 2 - shift) | (places > high / 2 - shift)).any(axis=-1)
        return bright, colour


def _black(frame: VideoFrame) -> int:
    full = frame.color_range == ColorRange.JPEG or frame.format.name.startswith("yuvj")
    return 0 if full else 16


def _tagged(new: VideoFrame, old: VideoFrame) -> VideoFrame:
    for tag in ("colorspace", "color_range", "color_primaries", "color_trc"):
        setattr(new, tag, getattr(old, tag))
    return new


def _is_out_of_memory(error: Exception) -> bool:
    """torch has a type of its own for this, but only for what its allocator asks for."""
    import torch

    return isinstance(error, torch.OutOfMemoryError) or (
        isinstance(error, torch.AcceleratorError) and "out of memory" in str(error)
    )


def release_unused_gpu_memory() -> None:
    """Give back what torch keeps for later pictures. All videos have to be finished."""
    import torch

    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


class CpuResampler:
    """Draws decoded pictures in the memory of the computer."""

    def __init__(self, resampling: Resampling) -> None:
        self._resampling = resampling
        self._tables = [
            cv2.split(table)
            for table in (resampling.positions, resampling.colour_positions())
        ]
        self._outside: tuple[NDArray[np.bool_], NDArray[np.bool_]] | None = None

    def __call__(self, frame: VideoFrame) -> VideoFrame:
        if self._outside is None:
            self._outside = self._resampling.outside(frame.width, frame.height)
        planes = []
        for index, plane in enumerate(frame.planes):
            x, y = self._tables[min(index, 1)]
            stored = np.from_dlpack(plane).astype(np.uint8, copy=False)
            drawn = cv2.remap(stored, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            drawn[self._outside[min(index, 1)]] = 128 if index else _black(frame)
            planes.append(drawn)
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
        self._outside: list[torch.Tensor] = []

    def _load_tables(self, frame: VideoFrame) -> None:
        """Put the positions on the GPU, counted from -1 to 1 across the stored picture."""
        import torch

        try:
            torch.cuda.init()
        except (RuntimeError, AssertionError) as error:  # such as a torch without CUDA
            if _is_out_of_memory(error):
                raise
            raise GpuVideoUnavailable(f"torch が GPU を使えません: {error}") from error
        for table, part in (
            (self._resampling.positions, 1),
            (self._resampling.colour_positions(), 2),
        ):
            size = (frame.width // part - 1, frame.height // part - 1)
            last = np.array(size, np.float32)
            self._grids.append(torch.from_numpy(table * 2 / last - 1)[None].cuda())
        for outside in self._resampling.outside(frame.width, frame.height):
            self._outside.append(torch.from_numpy(outside)[..., None].cuda())

    def _draw(self, plane: torch.Tensor, index: int, black: int) -> torch.Tensor:
        """The new samples [height, width, channels] of a stored plane."""
        import torch

        height, width = plane.shape[:2]
        stored = plane.reshape(height, width, -1).permute(2, 0, 1)[None].float()
        drawn = torch.nn.functional.grid_sample(
            stored,
            self._grids[index],
            mode="bicubic",
            padding_mode="border",
            align_corners=True,
        )
        drawn = drawn[0].permute(1, 2, 0).round_().clamp_(0, 255)
        return drawn.masked_fill_(self._outside[index], black)

    def __call__(self, frame: VideoFrame) -> VideoFrame:
        import torch

        width, height = self._resampling.size
        row = -(-width // _ROW_BYTES) * _ROW_BYTES
        try:
            with torch.inference_mode():
                if not self._grids:
                    self._load_tables(frame)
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
        except (torch.OutOfMemoryError, torch.AcceleratorError) as error:
            if _is_out_of_memory(error):
                raise GpuVideoMemoryTaken(
                    "GPU の空きメモリが、画像を描き直すには足りません"
                ) from error
            raise GpuVideoUnavailable(f"GPU が画像を描き直せません: {error}") from error
        planes = (luma.__dlpack__(), colour.__dlpack__())
        return _tagged(VideoFrame.from_dlpack(planes, "nv12", cuda_context=self._context), frame)


__all__ = ["CpuResampler", "GpuResampler", "Resampling", "release_unused_gpu_memory"]

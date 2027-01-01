"""The same bits in fewer bytes: the two bytes of BF16 apart, and compressed on the CPU.

The low byte is close to noise, and the high byte has the sign and most of the exponent,
which hardly change within a channel. ``Lossless`` says how the bytes are put in order.
A file is cut into pieces of a few grids, so that threads can unpack them side by side.
The bytes are put together again on any device.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import torch
from numpy.typing import NDArray
from torch import Tensor

from .schemes import Parts, checked

Bytes: TypeAlias = NDArray[np.uint8]
PIECE = 8  # grids


@dataclass(frozen=True)
class Lossless:
    """``split``: the two bytes as they are, or the exponent apart from the other bits.
    ``order``: which numbers are neighbours, those of a token or those of a channel.
    ``change``: only the bits that differ from the grid before, within a piece."""

    level: int  # of zstd. 0: LZ4
    split: Literal["bytes", "exponent"] = "bytes"
    order: Literal["token", "channel"] = "channel"
    change: bool = False

    def constants(self) -> Parts:
        return {}

    def _codec(self) -> pa.Codec:
        if self.level:
            return pa.Codec("zstd", compression_level=self.level)
        return pa.Codec("lz4_raw")

    def _ordered(self, grid: Tensor) -> tuple[Bytes, Bytes]:
        """The high and the low bytes of a piece, [t,H,W,D]."""
        pairs = grid.contiguous().view(torch.uint8).unflatten(-1, (-1, 2))
        if self.change:
            pairs = torch.cat((pairs[:1], pairs[1:] ^ pairs[:-1]))
        low, high = pairs[..., 0], pairs[..., 1]
        if self.split == "exponent":
            high, low = (high << 1) | (low >> 7), (high & 128) | (low & 127)
        if self.order == "channel":
            high, low = (x.movedim(-1, 0) for x in (high, low))
        return high.contiguous().numpy().ravel(), low.contiguous().numpy().ravel()

    def encode(self, grid: Tensor) -> Parts:
        codec = self._codec()
        packed = [
            np.frombuffer(codec.compress(x), np.uint8)
            for piece in checked(grid).cpu().split(PIECE)
            for x in self._ordered(piece)
        ]
        return dict(
            packed=torch.from_numpy(np.concatenate(packed)),
            sizes=torch.tensor([x.size for x in packed], dtype=torch.int64),
            shape=torch.tensor(grid.shape, dtype=torch.int64),
        )

    def unpack(
        self,
        parts: Parts,
        out: Tensor | None = None,
        pool: ThreadPoolExecutor | None = None,
    ) -> Tensor:
        """All bytes on the CPU, high and low in turn for every piece. This is the slow
        part, and ``join`` the rest."""
        t, cells = int(parts["shape"][0]), int(parts["shape"][1:].prod())
        grids = [min(PIECE, t - i) for i in range(0, t, PIECE) for _ in range(2)]
        ends = np.cumsum([n * cells for n in grids])
        cuts = np.cumsum(parts["sizes"].numpy())
        if len(cuts) != len(grids) or cuts[-1] != len(parts["packed"]):
            raise ValueError("The sizes of the pieces disagree with the bytes")
        if out is None:
            out = torch.empty(2 * t * cells, dtype=torch.uint8)
        source, target = parts["packed"].numpy(), out.numpy()
        codec = self._codec()  # it lets the other threads run

        def piece(i: int) -> None:
            begin, place = (int(x[i - 1]) if i else 0 for x in (cuts, ends))
            size = int(ends[i]) - place
            found = codec.decompress(source[begin : cuts[i]], size)
            target[place : ends[i]] = np.frombuffer(found, np.uint8)

        run = map if pool is None else pool.map
        for _ in run(piece, range(len(grids))):
            pass
        return out

    def join(self, unpacked: Tensor, shape: tuple[int, ...]) -> Tensor:
        t, *cells = shape
        pieces, begin = [], 0
        for first in range(0, t, PIECE):
            n = min(PIECE, t - first)
            size = n * int(np.prod(cells))
            planes = unpacked[begin : begin + 2 * size].view(2, -1)
            begin += 2 * size
            if self.order == "channel":
                planes = planes.view(2, cells[-1], n, *cells[:-1]).movedim(1, -1)
            high, low = planes.reshape(2, n, *cells)
            if self.split == "exponent":
                high, low = (low & 128) | (high >> 1), (high << 7) | (low & 127)
            pairs = torch.stack((low, high), -1)
            if self.change:
                for i in range(1, n):
                    pairs[i] ^= pairs[i - 1]
            pieces.append(pairs.flatten(-2).contiguous().view(torch.bfloat16))
        return torch.cat(pieces)

    def decode(self, parts: Parts) -> Tensor:
        """On the device of ``parts``, but the threads are of the CPU."""
        device = parts["packed"].device
        on_cpu = {k: v.cpu() for k, v in parts.items()}
        shape = tuple(int(n) for n in on_cpu["shape"])
        return self.join(self.unpack(on_cpu).to(device), shape)


def orders() -> dict[str, Lossless]:
    """The 24 of E037."""
    return {
        f"QL-{'lz4' if level == 0 else f'zstd{level}'}-{split}-{order}"
        + ("-change" if change else ""): Lossless(level, split, order, change)
        for level in (1, 3, 0)
        for split in ("bytes", "exponent")
        for order in ("token", "channel")
        for change in (False, True)
    }

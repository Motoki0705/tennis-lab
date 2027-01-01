"""A grid that files, the RAM and the way to the GPU hold as the codes of a scheme.

Its size counts in BF16 numbers like that of every other grid, so the same storage,
buffers and limits are for both. The network gets BF16 as before: the codes become the
grid again in the place on the GPU where an update expects it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import torch
from torch import Tensor

from ..features.inputs import Row
from .schemes import kept
from .store import header

NAMES = {torch.float16: "F16", torch.uint8: "U8"}  # in a safetensors file


@dataclass(frozen=True)
class Packed:
    scheme: str
    shape: tuple[int, ...]  # of the grid
    source_sha256: str  # of the file that has it in BF16

    def _places(self) -> dict[str, tuple[torch.dtype, torch.Size, slice]]:
        """Of the parts among the bytes, in the order of a safetensors file."""
        found, start = {}, 0
        for name, (dtype, shape) in kept(self.scheme).layout(self.shape).items():
            stop = start + shape.numel() * dtype.itemsize
            found[name] = dtype, shape, slice(start, stop)
            start = stop
        return found

    def names(self) -> list[str]:
        """The parts, in the order of their bytes."""
        return [*self._places()]

    @property
    def elements(self) -> int:
        """BF16 numbers that take the same room."""
        *_, (_, _, last) = self._places().values()
        count, odd = divmod(int(last.stop), int(torch.bfloat16.itemsize))
        if odd:
            raise ValueError(f"Grids {self.shape} have an odd number of codes")
        return count

    def metadata(self) -> dict[str, str]:
        """What the file says about itself."""
        scheme = kept(self.scheme)
        head = header(self.scheme, scheme, self.shape, self.source_sha256)
        return {"grid": json.dumps(head, sort_keys=True)}

    def header(self) -> Row:
        """The whole header that the file has to have."""
        return {"__metadata__": self.metadata()} | {
            name: dict(
                dtype=NAMES[dtype],
                shape=list(shape),
                data_offsets=[place.start, place.stop],
            )
            for name, (dtype, shape, place) in self._places().items()
        }

    def decode(self, flat: Tensor, out: Tensor) -> Tensor:
        """The bytes ``flat``, counted as BF16 numbers, as the grid in ``out``."""
        raw = flat.view(torch.uint8)
        parts = {
            name: raw[place].view(dtype).view(shape)
            for name, (dtype, shape, place) in self._places().items()
        }
        return kept(self.scheme).decode(parts, out.view(self.shape))

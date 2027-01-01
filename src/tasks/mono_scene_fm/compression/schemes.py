"""Ways to hold the grids of the encoder in about 8 bits for a number (E037).

Every scheme turns a grid, BF16 [T,H,W,D], into the few tensors that a file holds, and
these back into BF16 on any device. Nothing else reads them, so the network gets the same
kind of input as before. Most schemes cut the numbers into groups with one FP16 number
each: the size of a step, or the length of the group.

A grid that a scheme cannot hold is refused. Only ``PerChannel`` with the steps of other
files can meet a number beyond its largest code, and it counts them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import cache
from typing import NamedTuple, Protocol

import numpy as np
import torch
from torch import Tensor

Parts = dict[str, Tensor]
GROUP = 32
PATCH = (4, 8)  # cells of one channel that share a step
LARGEST_FLOAT8 = 448.0  # of E4M3
AT_ONCE = 16  # grids, for the memory
SEED = 5089


def checked(grid: Tensor) -> Tensor:
    if grid.ndim != 4 or grid.dtype != torch.bfloat16:
        raise ValueError(f"Expected BF16 [T,H,W,D], got {grid.dtype} {grid.shape}")
    if not grid.isfinite().all():
        raise ValueError("The grid has numbers that are not finite")
    return grid


def short(values: Tensor) -> Tensor:
    found = values.to(torch.float16)
    if not found.isfinite().all():
        raise ValueError("A number of a group is too large for FP16")
    return found


def divide(x: Tensor, by: Tensor) -> Tensor:
    """0 where a whole group is 0, or so small that its FP16 number is."""
    return torch.where(by > 0, x / by, 0)


def repack(codes: Tensor, bits: int, into: int) -> Tensor:
    """The last axis, numbers of ``bits`` bits, as numbers of ``into`` bits. One of the
    two is 8. Every eight codes take whole bytes, and the first code has the lowest bits."""
    word = 8 * min(bits, into)
    have, want = (torch.arange(0, word, n, device=codes.device) for n in (bits, into))
    words = (codes.unflatten(-1, (-1, len(have))).long() << have).sum(-1)
    found: Tensor = (words[..., None] >> want) & (2**into - 1)
    return found.to(torch.uint8).flatten(-2)


# Rotations, by the right of a group.


def hadamard(size: int) -> Tensor:
    """Symmetric and its own inverse."""
    found = torch.ones(1, 1)
    while len(found) < size:
        found = torch.cat(
            (torch.cat((found, found), 1), torch.cat((found, -found), 1)), 0
        )
    if len(found) != size:
        raise ValueError(f"No such transform of {size} numbers")
    return found / math.sqrt(size)


@cache
def random_rotation(size: int, seed: int = SEED) -> Tensor:
    """Evenly from all orthogonal matrices: the QR factor of a normal matrix."""
    rng = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(size, size, generator=rng, dtype=torch.float64))
    found: Tensor = (q * r.diagonal().sign()).float()
    return found


@cache
def lloyd_max(size: int, levels: int) -> Tensor:
    """The values that stand for one coordinate of a random unit vector of ``size``
    numbers with the least squared error, as in TurboQuant (arXiv 2504.19874, 3.1)."""
    sigma = size**-0.5
    edge = min(1.0, 12 * sigma)
    x = np.linspace(-edge, edge, 2**20 + 1)
    middle = (x[1:] + x[:-1]) / 2
    density = np.exp((size - 3) / 2 * np.log1p(-(middle**2)))
    mass = np.concatenate(([0.0], np.cumsum(density)))
    moment = np.concatenate(([0.0], np.cumsum(density * middle)))
    # Where the best steps are for many levels: as dense as the third root.
    share = np.cumsum(np.cbrt(density))
    values = np.interp((np.arange(levels) + 0.5) / levels, share / share[-1], middle)
    for _ in range(20_000):
        cuts = np.concatenate(([-edge], (values[1:] + values[:-1]) / 2, [edge]))
        found = np.diff(np.interp(cuts, x, moment)) / np.diff(np.interp(cuts, x, mass))
        moved = np.abs(found - values).max()
        values = found
        if moved < 1e-7 * sigma:
            return torch.from_numpy((values - values[::-1]) / 2).float()
    raise RuntimeError("The values for the codes have not settled")


# One group of numbers, on the last axis: codes of a byte, and one FP16 number.


class Coder(Protocol):
    bits: int

    def encode(self, group: Tensor) -> tuple[Tensor, Tensor]: ...
    def decode(self, codes: Tensor, number: Tensor) -> Tensor: ...


class Even:
    """Equal steps, up to the largest number of the group, after a rotation or none."""

    def __init__(self, bits: int = 8, rotation: Tensor | None = None):
        self.bits, self.top, self.rotation = bits, 2 ** (bits - 1) - 1, rotation
        self._there: dict[torch.device, Tensor] = {}

    def _rotation(self, device: torch.device) -> Tensor:
        """Moved there once: a copy from here waits for all copies before it."""
        assert self.rotation is not None
        if device not in self._there:
            self._there[device] = self.rotation.to(device)
        return self._there[device]

    def encode(self, group: Tensor) -> tuple[Tensor, Tensor]:
        if self.rotation is not None:
            group = group @ self._rotation(group.device)
        step = short(group.abs().amax(-1, keepdim=True) / self.top)
        # FP16 may have made the step a little smaller.
        codes = divide(group, step.float()).round().clamp(-self.top, self.top)
        return (codes + self.top).to(torch.uint8), step

    def decode(self, codes: Tensor, number: Tensor) -> Tensor:
        group: Tensor = (codes.float() - self.top) * number.float()
        if self.rotation is not None:
            group = group @ self._rotation(group.device).mT
        return group


class Fitted:
    """The length of the group, and where its direction lies after a random rotation."""

    def __init__(self, size: int, bits: int = 8):
        self.bits, self.rotation = bits, random_rotation(size)
        self.values = lloyd_max(size, 2**bits)

    def encode(self, group: Tensor) -> tuple[Tensor, Tensor]:
        length = short(torch.linalg.vector_norm(group, dim=-1, keepdim=True))
        direction = divide(group, length.float()) @ self.rotation.to(group.device)
        cuts = ((self.values[1:] + self.values[:-1]) / 2).to(group.device)
        return torch.bucketize(direction, cuts, out_int32=True).to(torch.uint8), length

    def decode(self, codes: Tensor, number: Tensor) -> Tensor:
        direction = self.values.to(codes.device)[codes.int()]
        found: Tensor = (direction * number.float()) @ self.rotation.to(codes.device).mT
        return found


class Float8:
    """E4M3, with the largest number of the group at the largest one of the format."""

    bits = 8

    def encode(self, group: Tensor) -> tuple[Tensor, Tensor]:
        scale = short(group.abs().amax(-1, keepdim=True) / LARGEST_FLOAT8)
        x = divide(group, scale.float()).clamp(-LARGEST_FLOAT8, LARGEST_FLOAT8)
        return x.to(torch.float8_e4m3fn).view(torch.uint8), scale

    def decode(self, codes: Tensor, number: Tensor) -> Tensor:
        return codes.view(torch.float8_e4m3fn).float() * number.float()


# Which numbers are a group.


class Groups(NamedTuple):
    split: Callable[[Tensor], Tensor]  # [T,H,W,D] to groups on the last axis
    join: Callable[[Tensor], Tensor]


def channels(size: int) -> Groups:
    """Neighbouring channels of one token."""
    return Groups(
        lambda grid: grid.unflatten(-1, (-1, size)), lambda groups: groups.flatten(-2)
    )


def _patches(grid: Tensor) -> Tensor:
    cells: Tensor = grid.unflatten(2, (-1, PATCH[1])).unflatten(1, (-1, PATCH[0]))
    return cells.permute(0, 1, 3, 5, 2, 4).flatten(-2)  # [T,H/4,W/8,D,32]


def _cells(groups: Tensor) -> Tensor:
    cells: Tensor = groups.unflatten(-1, PATCH).permute(0, 1, 4, 2, 5, 3)
    return cells.flatten(3, 4).flatten(1, 2)


PATCHES = Groups(_patches, _cells)  # one channel of neighbouring tokens


# A whole grid.


class Scheme(Protocol):
    def constants(self) -> Parts:
        """What all files share, and no file holds."""

    def encode(self, grid: Tensor) -> Parts: ...
    def decode(self, parts: Parts) -> Tensor: ...


def _by_grids(grid: Tensor, encode: Callable[[Tensor], Parts]) -> Parts:
    found = [encode(part.float()) for part in checked(grid).split(AT_ONCE)]
    return {name: torch.cat([part[name] for part in found]) for name in found[0]}


def _into_bf16(
    parts: Parts, decode: Callable[[Parts], Tensor], out: Tensor | None = None
) -> Tensor:
    pieces = zip(*(v.split(AT_ONCE) for v in parts.values()), strict=True)
    found = (decode(dict(zip(parts, p, strict=True))) for p in pieces)
    if out is None:
        return torch.cat([x.to(torch.bfloat16) for x in found])
    for place, x in zip(out.split(AT_ONCE), found, strict=True):
        place.copy_(x)
    return out


class Grouped:
    def __init__(self, groups: Groups, coder: Coder):
        self.groups, self.coder = groups, coder

    def constants(self) -> Parts:
        found = {k: getattr(self.coder, k, None) for k in ("rotation", "values")}
        return {k: v for k, v in found.items() if v is not None}

    def _encode(self, grid: Tensor) -> Parts:
        codes, number = self.coder.encode(self.groups.split(grid))
        if self.coder.bits < 8:
            codes = repack(codes, self.coder.bits, 8)
        return dict(codes=codes, number=number.squeeze(-1))

    def encode(self, grid: Tensor) -> Parts:
        return _by_grids(grid, self._encode)

    def _decode(self, parts: Parts) -> Tensor:
        codes = parts["codes"]
        if self.coder.bits < 8:
            codes = repack(codes, 8, self.coder.bits)
        return self.groups.join(self.coder.decode(codes, parts["number"][..., None]))

    def decode(self, parts: Parts, out: Tensor | None = None) -> Tensor:
        """Into ``out``, if there is a place for the grid already."""
        return _into_bf16(parts, self._decode, out)

    def layout(self, shape: Sequence[int]) -> dict[str, tuple[torch.dtype, torch.Size]]:
        """The types and shapes of the parts, for a grid of this shape."""
        if self.coder.bits != 8:
            raise ValueError("Expected a byte for every number")
        groups = self.groups.split(torch.empty(tuple(shape), device="meta")).shape
        return dict(number=(torch.float16, groups[:-1]), codes=(torch.uint8, groups))


class Best:
    """For every group the coder with the least squared error of what it gives back."""

    def __init__(self, groups: Groups, coders: Sequence[Coder]):
        self.groups, self.coders = groups, coders
        self.bits = (len(coders) - 1).bit_length()

    def constants(self) -> Parts:
        return {
            f"{name}-{i}": value
            for i, coder in enumerate(self.coders)
            for name, value in Grouped(self.groups, coder).constants().items()
        }

    def _encode(self, grid: Tensor) -> Parts:
        group = self.groups.split(grid)
        tried = [coder.encode(group) for coder in self.coders]
        errors = [
            (c.decode(*t).to(torch.bfloat16).float() - group).square().sum(-1)
            for c, t in zip(self.coders, tried, strict=True)
        ]
        best = torch.stack(errors).argmin(0)
        codes, number = tried[0]
        for i, (other, its) in enumerate(tried[1:], 1):
            codes = torch.where((best == i)[..., None], other, codes)
            number = torch.where((best == i)[..., None], its, number)
        return dict(
            codes=codes, number=number.squeeze(-1), coder=repack(best, self.bits, 8)
        )

    def encode(self, grid: Tensor) -> Parts:
        return _by_grids(grid, self._encode)

    def chosen(self, parts: Parts) -> Tensor:
        return repack(parts["coder"], 8, self.bits)

    def _decode(self, parts: Parts) -> Tensor:
        codes, number = parts["codes"], parts["number"][..., None]
        chosen = self.chosen(parts)[..., None]
        if (chosen >= len(self.coders)).any():
            raise ValueError("A group names a coder that does not exist")
        found = self.coders[0].decode(codes, number)
        for i, coder in enumerate(self.coders[1:], 1):
            found = torch.where(chosen == i, coder.decode(codes, number), found)
        return self.groups.join(found)

    def decode(self, parts: Parts) -> Tensor:
        return _into_bf16(parts, self._decode)


class WithLargest:
    """The largest number of each group by itself in BF16, and even steps for the rest.
    The code −128, here 255, marks its place."""

    def __init__(self, groups: Groups):
        self.groups, self.coder = groups, Even()

    def constants(self) -> Parts:
        return {}

    def _encode(self, grid: Tensor) -> Parts:
        group = self.groups.split(grid)
        place = group.abs().argmax(-1, keepdim=True)
        codes, step = self.coder.encode(group.scatter(-1, place, 0.0))
        return dict(
            codes=codes.scatter(-1, place, 255),
            number=step.squeeze(-1),
            largest=group.gather(-1, place).squeeze(-1).to(torch.bfloat16),
        )

    def encode(self, grid: Tensor) -> Parts:
        return _by_grids(grid, self._encode)

    def _decode(self, parts: Parts) -> Tensor:
        codes = parts["codes"]
        group = self.coder.decode(codes, parts["number"][..., None])
        largest = parts["largest"][..., None].float()
        return self.groups.join(torch.where(codes == 255, largest, group))

    def decode(self, parts: Parts) -> Tensor:
        return _into_bf16(parts, self._decode)


class PerChannel:
    """One step for each channel, of all files or, without ``steps``, of this file."""

    top = 127

    def __init__(self, steps: Tensor | None = None):
        if steps is not None and not (steps > 0).all():
            raise ValueError("Every channel needs a step")
        self.steps = steps

    def constants(self) -> Parts:
        return {} if self.steps is None else dict(steps=self.steps)

    def encode(self, grid: Tensor) -> Parts:
        largest = checked(grid).abs().amax((0, 1, 2)).float()
        steps = (
            short(largest / self.top).float()
            if self.steps is None
            else self.steps.to(grid.device)
        )
        codes, beyond = [], torch.zeros(1, dtype=torch.int64, device=grid.device)
        for part in grid.split(AT_ONCE):
            x = divide(part.float(), steps).round()
            if self.steps is not None:
                beyond += (x.abs() > self.top).sum()
            codes.append(x.clamp(-self.top, self.top).to(torch.int8))
        own = dict(steps=short(steps)) if self.steps is None else dict(beyond=beyond)
        return dict(codes=torch.cat(codes), **own)

    def decode(self, parts: Parts) -> Tensor:
        steps = parts["steps"].float() if self.steps is None else self.steps
        steps = steps.to(parts["codes"].device)
        return _into_bf16(dict(codes=parts["codes"]), lambda p: p["codes"] * steps)


@cache
def kept(name: str) -> Grouped:
    """Those that the rule of E037 lets into a training."""
    coders = {"Q1": lambda: Even(), "Q2": lambda: Even(rotation=hadamard(GROUP))}
    if name not in coders:
        raise ValueError(f"{name} is not a scheme for a training: {[*coders]}")
    return Grouped(channels(GROUP), coders[name]())


def schemes(steps: Tensor, width: int = 768) -> dict[str, Scheme]:
    """Those of E037 with a loss, by their names there. ``steps`` are for Qc."""
    wide = channels(GROUP)
    even, mixed = Even(), Even(rotation=hadamard(GROUP))
    fitted = Fitted(GROUP)
    return {
        "Q1": kept("Q1"),
        "Q1-G64": Grouped(channels(2 * GROUP), even),
        "Q1-P": Grouped(PATCHES, even),
        "Qc": PerChannel(steps),
        "Qf": PerChannel(),
        "Q2": kept("Q2"),
        "Q3-32": Grouped(wide, fitted),
        "Q3-768": Grouped(channels(width), Fitted(width)),
        "Q3-u-32": Grouped(wide, Even(rotation=random_rotation(GROUP))),
        "Q3-u-768": Grouped(channels(width), Even(rotation=random_rotation(width))),
        "Q4": Best(wide, (even, mixed, fitted)),
        "Q4-2": Best(wide, (even, mixed)),
        "F8": Grouped(wide, Float8()),
        "Q1-o": WithLargest(wide),
        "I7": Grouped(wide, Even(7)),
        "N7": Grouped(channels(width), Fitted(width, 7)),
    }

"""What a scheme of E037 gives back, without a file: to try it in a fixed model."""

from __future__ import annotations

import torch
from torch import Tensor

from .lossless import orders
from .schemes import checked, schemes


def restored(name: str, grid: Tensor, steps: Tensor | None = None) -> Tensor:
    """The BF16 grid [T,H,W,768] after ``name`` has encoded and decoded it, on its device.

    Q0 and the lossless ones give the same bits. Qc needs its ``steps``, those of all files
    that the comparison has measured. An unknown name stops.
    """
    if name == "Q0":
        return checked(grid)
    if name == "Qc" and steps is None:
        raise ValueError("Qc needs its steps")
    # The others do not look at them.
    known = schemes(torch.ones(grid.shape[-1]) if steps is None else steps) | orders()
    if name not in known:
        raise ValueError(f"{name} is not a scheme of E037: {['Q0', *known]}")
    scheme = known[name]
    found = scheme.decode(scheme.encode(grid))
    if found.shape != grid.shape or found.dtype != torch.bfloat16:
        raise ValueError(f"{name}: {found.dtype} {tuple(found.shape)}")
    return found

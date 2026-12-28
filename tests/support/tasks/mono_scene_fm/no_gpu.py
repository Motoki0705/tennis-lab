"""A GPU that is not there. Its tensors have a device, a type and a shape, but no values.

PyTorch then refuses what a real GPU refuses: tensors of both devices in one operation, or
of types that do not go together. Autocast is that of the GPU. Whoever asks for a value
gets 1, or yes.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

GPU = torch.device("cuda:0")
# The kernels want one type here. Without values PyTorch does not check it.
PRODUCTS = ("mm", "bmm", "addmm", "baddbmm", "_scaled_dot_product", "convolution")


class _Mode(FakeTensorMode):
    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        if func is torch.ops.aten._local_scalar_dense.default:
            return True if args[0].dtype == torch.bool else 1
        if func.overloadpacket.__name__.startswith(PRODUCTS):
            tensors = [x for x in args if isinstance(x, torch.Tensor)]
            types_ = {x.dtype for x in tensors if x.is_floating_point()}
            if len(types_) > 1:
                raise RuntimeError(f"{func}: expected the same dtype, got {types_}")
        return super().__torch_dispatch__(func, types, args, kwargs)


class _Generator(torch.Generator):
    device = GPU  # type: ignore[assignment]

    def __new__(cls, device: Any = None) -> _Generator:
        return super().__new__(cls)


@contextmanager
def pretended_gpu() -> Iterator[None]:
    """Make everything inside it, and modules with parameters on ``GPU`` from the start."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            torch.cuda.amp.common, "amp_definitely_not_available", lambda: False
        )
        patch.setattr(torch.cuda, "is_bf16_supported", lambda *_, **__: True)
        patch.setattr(torch, "Generator", _Generator)
        for name in ("synchronize", "reset_peak_memory_stats"):
            patch.setattr(torch.cuda, name, lambda *_: None)
        patch.setattr(torch.cuda, "max_memory_allocated", lambda *_: 1)
        with _Mode(allow_non_fake_inputs=False):
            yield

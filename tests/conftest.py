"""Global pytest fixtures shared across the whole test suite.

Keep this file dependency-light and domain-agnostic: seeding, tmp helpers and
generic dummy-tensor factories live here. Task-specific fixtures belong in a
``conftest.py`` directly under that task's test directory (for example
``tests/unit/tasks/base/conftest.py``).
"""

from __future__ import annotations

import random
from collections.abc import Callable

import numpy as np
import pytest
import torch

# ``torch.manual_seed`` also queues the seed for accelerators that are not in
# use yet, and formats the whole call stack to do so. Without an accelerator,
# only the CPU generator exists, and seeding it alone saves 1 ms per test.
_seed_torch = (
    torch.manual_seed
    if torch.accelerator.is_available()
    else torch.default_generator.manual_seed
)


@pytest.fixture(autouse=True)
def _deterministic_seed() -> None:
    """Seed Python / NumPy / Torch before every test for reproducibility.

    Autouse so individual tests never have to remember to seed; tests that need
    a specific seed can still re-seed locally.
    """
    random.seed(0)
    np.random.seed(0)
    _seed_torch(0)


@pytest.fixture
def rng() -> np.random.Generator:
    """A seeded NumPy ``Generator`` for tests that want explicit randomness."""
    return np.random.default_rng(1234)


@pytest.fixture
def torch_generator() -> torch.Generator:
    """A seeded CPU ``torch.Generator`` for reproducible stochastic ops."""
    generator = torch.Generator()
    generator.manual_seed(1234)
    return generator


@pytest.fixture
def make_image() -> Callable[..., torch.Tensor]:
    """Factory producing dummy CHW (or BCHW) float image tensors in ``[0, 1]``."""

    def _make_image(
        *,
        channels: int = 3,
        height: int = 8,
        width: int = 8,
        batch: int | None = None,
    ) -> torch.Tensor:
        shape: tuple[int, ...] = (channels, height, width)
        if batch is not None:
            shape = (batch, *shape)
        return torch.rand(*shape)

    return _make_image


@pytest.fixture
def wav_writer() -> Callable[..., None]:
    """Factory writing mono float samples in [-1, 1] as 16-bit PCM WAV.

    Shared by audio-utility and audio-sync tests (test modules cannot import
    from each other because ``tests`` is not a package).
    """

    def _write_wav(path: object, samples: np.ndarray, sample_rate: int) -> None:
        import av

        pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)[None, :]
        with av.open(str(path), mode="w") as container:
            stream = container.add_stream("pcm_s16le", rate=sample_rate, layout="mono")
            frame = av.AudioFrame.from_ndarray(pcm16, format="s16", layout="mono")
            frame.sample_rate = sample_rate
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)

    return _write_wav

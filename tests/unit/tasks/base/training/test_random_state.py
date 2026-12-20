"""A fresh process must continue all model/augmentation RNG streams."""


import pytest

from src.tasks.base.training.random_state import (
    capture_random_state,
    restore_random_state,
)


def test_missing_rng_stream_is_rejected():
    state = capture_random_state()
    del state["numpy"]
    with pytest.raises(KeyError, match="numpy"):
        restore_random_state(state)

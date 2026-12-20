"""Shuffle/iterator RNG continues at the next epoch independently of the model."""

import pytest
from torch.utils.data import DataLoader

from src.tasks.base.data.loader_state import LoaderRNGDataModule
from tests.support.tasks.base.data.loader_state_fixtures import _epoch


def test_evaluation_iterator_does_not_advance_train_order():
    data = LoaderRNGDataModule(loader_seed=123)
    other = LoaderRNGDataModule(loader_seed=123)
    list(DataLoader(list(range(11)), generator=data.loader_generator("validate")))
    assert _epoch(data) == _epoch(other)


def test_missing_loader_stage_is_rejected():
    data = LoaderRNGDataModule(loader_seed=123)
    checkpoint = data.state_dict()
    del checkpoint["loader_rng"]["train"]
    with pytest.raises(ValueError, match="stages"):
        data.load_state_dict(checkpoint)


def test_loader_accepts_the_full_unsigned_torch_seed_range():
    seed = 2**64 - 1
    assert _epoch(LoaderRNGDataModule(loader_seed=seed)) == _epoch(
        LoaderRNGDataModule(loader_seed=seed)
    )

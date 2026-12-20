import torch

from src.tasks.base.data.loader_state import LoaderRNGDataModule
from tests.support.tasks.base.data.loader_state_fixtures import _epoch


def test_fresh_loader_continues_shuffled_epochs_and_preserves_model_rng():
    data = LoaderRNGDataModule(loader_seed=123)
    first = _epoch(data)
    checkpoint = data.state_dict()
    before = torch.get_rng_state().clone()
    second = _epoch(data)
    assert first != second and sorted(second) == list(range(11))
    assert torch.equal(torch.get_rng_state(), before)
    fresh = LoaderRNGDataModule(loader_seed=456)
    fresh.load_state_dict(checkpoint)
    assert _epoch(fresh) == second
    torch.testing.assert_close(fresh.state_dict(), data.state_dict(), rtol=0, atol=0)

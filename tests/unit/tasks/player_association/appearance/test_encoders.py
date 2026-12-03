import pytest
import torch

from src.tasks.player_association.appearance.encoders import _normalize_embedding_rows


@pytest.mark.parametrize("batch_size", range(1, 17))
def test_embedding_normalization_is_bitwise_independent_of_batch(batch_size: int) -> None:
    generator = torch.Generator().manual_seed(3321)
    anchor = torch.randn((1, 1280), generator=generator).half()
    anchor[0, 7] = -0.0
    expected = _normalize_embedding_rows(anchor).numpy().tobytes()

    companions = torch.randn((2, batch_size, 1280), generator=generator).half()
    for peers in companions:
        for position in range(batch_size):
            features = peers.clone()
            features[position] = anchor[0]
            embeddings = _normalize_embedding_rows(features)
            assert embeddings.shape == features.shape
            assert embeddings.dtype == torch.float32
            assert embeddings[position].numpy().tobytes() == expected


def test_embedding_normalization_preserves_rows_across_blocks() -> None:
    features = torch.zeros((33, 129), dtype=torch.float64)
    features[:, 0] = 3.0
    features[1::2, 0] = -3.0
    features[:, -1] = 4.0
    features[15].zero_()
    features[16].zero_()
    features[16, -1] = 2.5e-13

    expected = torch.zeros(features.shape, dtype=torch.float32)
    expected[:, 0] = 0.6
    expected[1::2, 0] = -0.6
    expected[:, -1] = 0.8
    expected[15:17].zero_()
    expected[16, -1] = 0.25
    normalized = _normalize_embedding_rows(features)
    assert normalized.dtype == torch.float32
    assert torch.equal(normalized, expected)


def test_embedding_normalization_preserves_empty_batch() -> None:
    embeddings = _normalize_embedding_rows(torch.empty((0, 1280), dtype=torch.float16))
    assert embeddings.shape == (0, 1280)
    assert embeddings.dtype == torch.float32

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


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_embedding_normalization_handles_offset_fp32_views_across_blocks(
    device: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable for the FP32 offset-view comparison")

    generator = torch.Generator().manual_seed(3321)
    anchors = torch.randn((3, 1280), generator=generator).to(device)
    expected = [_normalize_embedding_rows(row[None]).cpu().numpy().tobytes() for row in anchors]
    normalize = torch.nn.functional.normalize

    def check_layout(block: torch.Tensor, *, dim: int) -> torch.Tensor:
        assert block.shape == (16, 1280) and block.stride() == (1280, 1)
        assert block.dtype == torch.float32 and block.data_ptr() % 16 == 0
        return normalize(block, dim=dim)

    monkeypatch.setattr(torch.nn.functional, "normalize", check_layout)
    arrangements = {16: ((0, 7, 15), (15, 0, 7)), 33: ((0, 16, 32), (31, 15, 17))}
    for size, groups in arrangements.items():
        features = torch.empty(size * 1280 + 1, dtype=torch.float32, device=device)[1:].view(size, 1280)
        assert features.is_contiguous() and features.data_ptr() % 16 == 4
        for positions in groups:
            features.copy_(torch.randn((size, 1280), generator=generator))
            features[list(positions)] = anchors
            result = _normalize_embedding_rows(features)
            assert result.shape == features.shape
            for position, single_row in zip(positions, expected, strict=True):
                assert result[position].cpu().numpy().tobytes() == single_row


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

import torch

from src.tasks.ball_detection.model_io.mdd_temporal import build_temporal_model
from tests.support.tasks.ball_detection.temporal import small_model


def test_queries_read_same_time_images_then_mix_over_real_timestamps() -> None:
    torch.manual_seed(41)
    model = build_temporal_model(small_model("query", dropout=0.0))
    block = model.blocks[0].eval()
    queries = torch.randn(1, 32, 16)
    patches = torch.randn(1, 32, 5, 16)
    original = patches.clone()
    changed = patches.clone()
    changed[:, 0, :, 0] += 4
    times = torch.arange(32)[None].float() / 30
    captures: list[torch.Tensor] = []

    def capture(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        captures.append(args[0].detach().clone())

    hook = block.temporal.register_forward_pre_hook(capture)
    with torch.no_grad():
        first = block(queries, patches, times)
        second = block(queries, changed, times)
        slower = block(queries, patches, times * 4)
    hook.remove()
    torch.testing.assert_close(patches, original, rtol=0, atol=0)
    assert not torch.allclose(captures[0][:, 0], captures[1][:, 0])
    torch.testing.assert_close(captures[0][:, 1:], captures[1][:, 1:], rtol=0, atol=0)
    assert not torch.allclose(first[:, 1:], second[:, 1:])
    assert not torch.allclose(first, slower)

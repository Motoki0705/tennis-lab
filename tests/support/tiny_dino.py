from pathlib import Path

import pytest
import torch

from src.submodules.models import DinoPersonDetector


class _TinyDino(torch.nn.Module):
    """Input-dependent CPU outputs; no upstream weights or CUDA op required."""

    def __init__(self) -> None:
        super().__init__()
        self.inputs: list[torch.Tensor] = []

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        assert not torch.is_grad_enabled()
        self.inputs.append(images.clone())
        logits = images.new_full((len(images), 4, 91), -10.0)
        logits[:, :, 1] = images.new_tensor([-1.0, 0.0, 2.0, 2.0])
        boxes = images.new_tensor(
            [[0.8, 0.5, 0.1, 0.2], [0.8, 0.5, 0.1, 0.2],
             [0.25, 0.5, 0.2, 0.2], [0.26, 0.5, 0.2, 0.2]]
        ).repeat(len(images), 1, 1)
        # Distinguish images even when resizing makes their shapes identical.
        boxes[:, :, 0] += images[:, 0, 0, 0, None] * 0.02
        return {"pred_logits": logits, "pred_boxes": boxes}


@pytest.fixture
def tiny_detector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[DinoPersonDetector, _TinyDino, list[bool]]:
    detector = DinoPersonDetector(
        checkpoint=tmp_path / "dino.pth", repository=tmp_path / "DINO",
        device="cpu", confidence=0.5, short_side=8, max_long_side=16,
    )
    model = _TinyDino()
    loads: list[bool] = []

    def load() -> None:
        loads.append(True)
        detector._model = model

    monkeypatch.setattr(detector, "_load_impl", load)
    return detector, model, loads

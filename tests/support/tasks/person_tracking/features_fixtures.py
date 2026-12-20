import torch


class Encoder:
    name = 'test-prompt-aware'
    input_size = (16, 8)
    dimension = 2
    prompts: list[torch.Tensor]

    def __init__(self) -> None:
        self.prompts = []

    def embed(self, crops: torch.Tensor, prompts: torch.Tensor) -> torch.Tensor:
        assert crops.shape[1:] == (3, 16, 8)
        self.prompts.append(prompts)
        return torch.tensor([[1., 0.]]).repeat(len(crops), 1)

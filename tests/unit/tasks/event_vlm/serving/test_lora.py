import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from src.tasks.event_vlm.serving.lora import concatenate_adapters
from src.tasks.event_vlm.serving.registry.schema import HubSource


def test_joined_adapter_preserves_both_scaled_deltas(tmp_path: Path) -> None:
    revision = "a" * 40
    hub = HubSource(kind="hub", repo_id="fixture/base", revision=revision)
    a = "base_model.model.layers.0.proj.lora_A.weight"
    b = "base_model.model.layers.0.proj.lora_B.weight"
    parent, child = tmp_path / "parent", tmp_path / "child"
    for path, alpha, A, B in (
        (parent, 2, [[2.0, -1.0]], [[3.0], [1.0]]),
        (child, 4, [[-2.0, 3.0]], [[1.0], [4.0]]),
    ):
        path.mkdir()
        (path / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "task_type": "CAUSAL_LM",
                    "base_model_name_or_path": str(path),
                    "bias": "none",
                    "revision": revision,
                    "target_modules": ["proj"],
                    "r": 1,
                    "lora_alpha": alpha,
                }
            ),
            encoding="utf-8",
        )
        save_file(
            {a: torch.tensor(A), b: torch.tensor(B)}, path / "adapter_model.safetensors"
        )

    output = tmp_path / "joined"
    concatenate_adapters(parent, child, output, hub=hub)
    weights = load_file(output / "adapter_model.safetensors")
    config = json.loads((output / "adapter_config.json").read_bytes())
    assert config["base_model_name_or_path"] == "fixture/base"
    assert (config["r"], config["lora_alpha"]) == (2, 6)
    torch.testing.assert_close(
        (weights[b] @ weights[a]) * 3, torch.tensor([[4.0, 6.0], [-28.0, 46.0]])
    )

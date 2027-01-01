"""The report of a small grid on the CPU has every part that E037 wants."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from src.tasks.mono_scene_fm.compression import speed


def test_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    grid = torch.randn(2, 4, 8, 768).to(torch.bfloat16)
    save_file(dict(features=grid), tmp_path / "grid.safetensors")
    save_file(dict(steps=torch.full((768,), 0.05)), tmp_path / "steps.safetensors")
    name, output = "QL-zstd1-bytes-channel", tmp_path / "speed.json"
    monkeypatch.setattr(
        "sys.argv",
        f"speed {tmp_path}/grid.safetensors --steps {tmp_path}/steps.safetensors "
        f"--output {output} --device cpu --lossy Q1 Qf --lossless {name}".split(),
    )
    speed.main()
    found = json.loads(output.read_text())
    assert found["bf16_bytes"] == 2 * 4 * 8 * 768 * 2 and list(found["lossy"]) == [
        "Q1",
        "Qf",
    ]
    rows = [x for row in found["lossy"].values() for x in row.values()]
    rows += found["lossless"][name].values()
    assert len(rows) == 2 * 2 + 1 + len(speed.THREADS) + 1
    for row in rows:
        middle = sorted(row["seconds"])[1]
        assert len(row["seconds"]) == 3
        assert row["gb_per_second"] == pytest.approx(found["bf16_bytes"] / middle / 1e9)


def test_apart() -> None:
    a = torch.tensor([[3.0, 4], [1, 0]])
    b = torch.tensor([[3.0, 4], [2, 0]])
    assert speed.apart(a, b) == dict(share_of_numbers=0.25, largest_relative=0.5)

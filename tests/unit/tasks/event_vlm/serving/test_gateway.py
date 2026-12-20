"""Replay integrity, decoded preview frames and evaluation defaults."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import av
import pytest

from src.tasks.event_vlm.serving.gateway.conditions import resolve
from src.tasks.event_vlm.serving.gateway.media import encode_preview
from src.tasks.event_vlm.serving.gateway.replay import pinned_rows
from tests.support.tasks.event_gateway import TOOL, _raw, _video


def test_pin_raw_before_parsing(tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    serialized = (_raw().model_dump_json() + "\n").encode()
    path.write_bytes(serialized)
    pin = hashlib.sha256(serialized).hexdigest()
    assert pinned_rows(path, pin)[0].final_answer == TOOL
    path.write_bytes(serialized + b"not JSONL")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pinned_rows(path, pin)


def test_preview_preserves_nonuniform_timestamps_and_rgb_order() -> None:
    with av.open(BytesIO(encode_preview(_video()))) as video:
        frames = list(video.decode(video=0))
    assert [frame.time for frame in frames] == [0, 0.1, 0.35]
    assert [
        int(frame.to_ndarray(format="rgb24").mean(axis=(0, 1)).argmax())
        for frame in frames
    ] == [0, 1, 2]


def test_run_a_condition_contains_pinned_training_sampling() -> None:
    name, condition, preset = resolve(
        "m2-grpo-runA-e01", qa=False, is_contact=True, overrides={}
    )
    assert name == "rl-run-a-training-sampling"
    assert preset == "evaluation"
    assert (
        condition.enable_thinking,
        condition.temperature,
        condition.top_p,
        condition.top_k,
        condition.max_new_tokens,
    ) == (True, 0.7, 0.8, 20, 1024)

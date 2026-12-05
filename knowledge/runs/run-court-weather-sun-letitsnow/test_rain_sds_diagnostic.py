"""Check that diagnostic hooks preserve gradients and classify the observed failure."""

import json
import os
from pathlib import Path

import pytest
import torch
from summarize_rain_sds import summarize


def test_vendor_trace_preserves_gradient_and_distinguishes_invalid_states(
    monkeypatch, capsys
):
    source = os.environ.get("I2710_LETITSNOW_DIAGNOSTIC_SOURCE")
    if not source:
        pytest.skip("Set the pinned diagnostic fork checkout to exercise its hooks")
    assert (Path(source) / "weather_diagnostics.py").is_file()
    monkeypatch.syspath_prepend(source)
    from weather_diagnostics import SDSTensorTrace

    value = torch.tensor([2.0, 3.0], requires_grad=True)
    trace = SDSTensorTrace(3, "view", 8, 128)
    hidden = value.square()
    trace.watch("hidden", hidden)
    hidden.sum().backward()
    trace.observe("missing", None)
    trace.observe("zero", torch.zeros(1))
    trace.observe("nan", torch.tensor([0.0, float("nan")]))
    trace.observe("inf", torch.tensor([0.0, float("inf")]))
    torch.testing.assert_close(value.grad, torch.tensor([4.0, 6.0]))
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()[1:]]
    assert [row["state"] for row in rows] == [
        "finite",
        "finite",
        "missing",
        "all_zero",
        "nonfinite",
        "nonfinite",
    ]
    assert rows[1]["phase"] == "backward"


def test_summary_separates_first_nonfinite_from_final_rgb_gradient():
    baseline = [
        {"event": "sds_update", "step": i, "view": f"view-{i}", "clip_start": 0}
        for i in (1, 2)
    ]
    start = {"event": "sds_trace_start", "step": 3, "clip_start": 1}
    first = {
        "event": "sds_tensor",
        "step": 3,
        "sequence": 1,
        "phase": "backward",
        "name": "vae.layer",
        "state": "nonfinite",
    }
    final = {**first, "sequence": 2, "name": "renderer.rgb_gradient"}
    lines = [json.dumps(row) for row in [*baseline, start, first, final]]
    lines.append(
        "FloatingPointError: Missing, all-zero or nonfinite Video-SDS RGB gradient"
    )
    report = summarize(lines, baseline, 1)
    assert report["outcome"] == "reproduced"
    assert report["first_nonfinite"] == first
    assert report["rgb_gradient"] == final

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from src.utils.inference_benchmark import (
    Backend,
    Batch,
    BenchmarkProtocol,
    BenchmarkReport,
)
from src.utils.inference_benchmark_inputs import TimingSchedule
from tests.support.knowledge.rfdetr import _SCRIPT


def test_speed_cli_passes_pinned_schedule_and_explicit_parity_policy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main = _SCRIPT["main"]
    model = _SCRIPT["Model"]
    protocol = BenchmarkProtocol(batch_sizes=(1, 2), warmup=2)
    schedule = TimingSchedule(protocol, (("image",),), "c" * 64)
    pins = SimpleNamespace(
        manifest={"id": "meiji_4cam/person-model-speed-v1"},
        manifest_sha256="a" * 64,
        timing_sha256="b" * 64,
    )
    batches: list[Batch[tuple[NDArray[np.uint8], ...]]] = [
        Batch(("image",), (np.zeros((1, 1, 3), np.uint8),))
    ]
    reason = "PT32計測はスコープ外（ユーザー判断 2026-11-25）"
    threads = {"torch": 2, "opencv": 12}

    def inspect_benchmark(case, inputs, adapters, **options):
        assert case.backend is Backend.PT16
        assert inputs is batches
        assert tuple(adapters) == (Backend.PT16,)
        assert case.settings["host_threads"] == threads["torch"] == 4
        assert case.settings["opencv_threads"] == threads["opencv"] == 1
        assert options == {
            "device": torch.device("cuda:0"),
            "dedicated_stream": True,
            "protocol": protocol,
            "conversion": (),
            "parity_not_evaluated_reason": reason,
        }
        return BenchmarkReport(case, protocol, (), parity_not_evaluated_reason=reason)

    monkeypatch.delenv("TENNIS_REPRO_DIR", raising=False)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: threads.update(torch=n))
    monkeypatch.setattr(torch, "get_num_threads", lambda: threads["torch"])
    monkeypatch.setattr(cv2, "setNumThreads", lambda n: threads.update(opencv=n))
    monkeypatch.setattr(cv2, "getNumThreads", lambda: threads["opencv"])
    monkeypatch.setattr(model, "open", lambda path, _: model(path))
    monkeypatch.setitem(main.__globals__, "benchmark", inspect_benchmark)
    monkeypatch.setitem(
        main.__globals__, "speed_batches", lambda *_: (pins, schedule, batches)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rfdetr.py",
            "--weights",
            "weights.pth",
            "--output-root",
            str(tmp_path),
            "speed",
            "--backend",
            "pt16",
            "--parity",
            "not_measured",
            "--batch-size",
            "1",
            "--speed-inputs",
            "inputs",
        ],
    )
    assert main() == 0
    path = tmp_path / "rfdetr-l/pt16/speed-b1/report.json"
    content = path.read_bytes()
    result = json.loads(content)
    assert result["status"] == "ok"
    assert result["parity_status"] == "not_evaluated"
    assert result["parity_not_evaluated_reason"] == reason
    assert result["case"]["input_manifest_sha256"] == "a" * 64
    assert result["case"]["settings"]["timing_protocol_sha256"] == "b" * 64
    assert result["case"]["settings"]["timed_input_ids_sha256"] == "c" * 64
    with pytest.raises(FileExistsError):
        main()
    assert path.read_bytes() == content

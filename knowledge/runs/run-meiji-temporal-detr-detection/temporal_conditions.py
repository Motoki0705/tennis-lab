"""Fixed comparison conditions and checked model construction."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, ParamSpec, Protocol, TypeVar

from protocol import FPS_DENOMINATOR, FPS_NUMERATOR
from sequence_contract import SequentialDetector

from src.utils.checksum import dual_sha256

TAQ = "taq-motr-mix"
MEMOTR = "memotr"
DECISION = "aa8495b8126e4078b60a5069fc4c1513"


@dataclass(frozen=True)
class Condition:
    model: str
    backend: str
    stride: int = 1
    qpn_interact_max_state: int | None = None
    long_memory_lambda: float | None = None

    @property
    def fps(self) -> float:
        return FPS_NUMERATOR / (FPS_DENOMINATOR * self.stride)

    def overrides(self) -> dict[str, int | float]:
        return {
            key: value
            for key, value in (
                ("qpn_interact_max_state", self.qpn_interact_max_state),
                ("long_memory_lambda", self.long_memory_lambda),
            )
            if value is not None
        }


CONDITIONS = {
    "taq-pt16-stride1": Condition(TAQ, "pt16"),
    "taq-pt16-stride2": Condition(TAQ, "pt16", stride=2),
    "taq-pt16-qpn-minus1": Condition(TAQ, "pt16", qpn_interact_max_state=-1),
    "memotr-pt16-stride1": Condition(MEMOTR, "pt16"),
    "memotr-pt16-stride2": Condition(MEMOTR, "pt16", stride=2),
    "memotr-pt16-memory-0": Condition(MEMOTR, "pt16", long_memory_lambda=0),
    "memotr-pt16-memory-0.04": Condition(MEMOTR, "pt16", long_memory_lambda=0.04),
    "taq-trt16-stride1": Condition(TAQ, "trt16"),
    "memotr-trt16-stride1": Condition(MEMOTR, "trt16"),
}

P = ParamSpec("P")
T = TypeVar("T")


class DetectorTiming(Protocol):
    def forward(self, name: str, operation: Callable[[], T]) -> T: ...

    def preprocess(self, operation: Callable[[], T]) -> T: ...


def _timed(
    operation: Callable[P, T], measure: Callable[[Callable[[], T]], T]
) -> Callable[P, T]:
    @wraps(operation)
    def run(*args: P.args, **kwargs: P.kwargs) -> T:
        return measure(lambda: operation(*args, **kwargs))

    return run


def require_trt_parity(
    path: Path,
    model: str,
    graph: Mapping[str, Any],
    plans: Mapping[str, str],
    source_pins: Mapping[str, str],
) -> str:
    """Require the successful PT16/TRT16 receipt for these graph and plan bytes."""
    payload = path.read_bytes()
    receipt = json.loads(payload)
    candidate, reference = receipt["candidate"], receipt["reference"]
    if (
        receipt["passed"] is not True
        or receipt["errors"]
        or reference["backend"] != "pt16"
        or candidate["backend"] != "trt16"
        or len(reference["frames"]) < 6
        or reference["frames"] != candidate["frames"]
        or candidate["reset_replay_exact"] is not True
        or candidate["export"] != graph
        or candidate.get("engine_plan_sha256") != plans
        or any(
            row["model"] != model or row["source_sha256"] != source_pins
            for row in (reference, candidate)
        )
        or not all(
            receipt["shared_detection_parity"][role]["passed"] is True
            for role in ("raw", "track")
        )
    ):
        raise ValueError(f"TensorRT parity does not certify the selected plans: {path}")
    return dual_sha256(path)


def set_ieee_fp32() -> None:
    import torch

    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"


def open_detector(
    condition: Condition,
    assets: Path,
    *,
    graphs: Path | None,
    parity: Path | None,
    timing: DetectorTiming | None = None,
) -> tuple[SequentialDetector, dict[str, Any]]:
    from export_temporal_onnx import MODELS, model_paths
    from memotr import MeMotrDetector
    from temporal_onnx import bind_host

    upstream, weights, _ = model_paths(assets, condition.model)
    load = MODELS[condition.model][0]
    if condition.backend == "pt16":
        if graphs is not None or parity is not None:
            raise ValueError("TensorRT graph and parity paths are exclusive to TRT16")
        set_ieee_fp32()
        detector = load(
            upstream=upstream,
            weights=weights,
            backend="pt16",
            device="cuda",
            input_fps=condition.fps,
            **condition.overrides(),
        )
        if timing is not None:
            detector.forward_frame = _timed(
                detector.forward_frame, lambda op: timing.forward("frame", op)
            )
            if isinstance(detector, MeMotrDetector):
                detector.update_memory = _timed(
                    detector.update_memory, lambda op: timing.forward("memory", op)
                )
        evidence: dict[str, Any] = {}
    else:
        from verify_temporal_onnx import (
            _artifacts,
            _init_trt_plugins,
            capture_source_pins,
            engine_plan_pins,
            read_engines,
            trt_executor,
        )

        if graphs is None or parity is None:
            raise ValueError("TRT16 requires both graph and passing parity receipts")
        graph = _artifacts(graphs, condition.model, {"plugin-fp16", "grid-fp16"})
        engines = read_engines(graphs, graph)
        plans = engine_plan_pins(engines)
        parity_sha256 = require_trt_parity(
            parity, condition.model, graph, plans, capture_source_pins()
        )
        detector = load(
            upstream=upstream,
            weights=weights,
            backend="pt32",
            device="cpu",
            input_fps=condition.fps,
        )
        _init_trt_plugins(graph["variant"])

        def timed_executor(name: str) -> Any:
            measure = None if timing is None else lambda op: timing.forward(name, op)
            return trt_executor(engines[name], measure)

        bind_host(
            detector,
            {name: timed_executor(name) for name in engines},
            graph["capacity"],
            "trt16",
        )
        evidence = {
            "export": graph,
            "engine_plan_sha256": plans,
            "parity_receipt_sha256": parity_sha256,
        }

    if timing is not None:
        detector.preprocess = _timed(detector.preprocess, timing.preprocess)
    return detector, evidence

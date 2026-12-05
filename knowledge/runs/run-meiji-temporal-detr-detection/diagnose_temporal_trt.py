"""Localize the baseline TensorRT discrepancy on identical graph input state."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from functools import partial
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
import torch
from export_temporal_onnx import load_pinned, model_paths
from qualification_metrics import sampled_device_peak
from sequence_contract import SeriesKey
from temporal_onnx import PLUGIN, Bindings, bind_host, learned_graphs
from torch import Tensor, nn
from verify_temporal_onnx import (
    _artifacts,
    _cuda_measurements,
    _head,
    _init_trt_plugins,
    engine_plan_pins,
    read_engines,
)

from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic
from src.utils.models.tensorrt_artifacts import (
    EXPORT_MANIFEST,
    ONNX_FILE,
    EngineBundle,
    ExportManifest,
    InputProfile,
)
from src.utils.models.tensorrt_build import build_bundle, export_bundle
from src.utils.models.tensorrt_runtime import TensorRTRunner

CLIP = "video_000/clip_004"
CAMERA = "cam3"
START, END = 250, 310
MEDIA_SHA256 = "2c0ca07ec45c641a055aabaffbb0753dfc4e82559443d19c3486269d8c9b25c6"
SAMPLE_LIMIT = 8192
DECODER = re.compile(r"/(?:decoder|query_generator)/layers\.\d+/")
MODELS = ("taq-motr-mix", "memotr")


def _frames(path: Path) -> Iterator[tuple[int, np.ndarray]]:
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError(f"Cannot open {path}")
        for index in range(START):
            if not video.grab():
                raise ValueError(f"Missing source frame {index}")
        for index in range(START, END + 1):
            read, frame = video.read()
            if not read:
                raise ValueError(f"Missing source frame {index}")
            yield index, frame
    finally:
        video.release()


def _save(path: Path, data: Mapping[str, Tensor | np.ndarray]) -> None:
    arrays = {
        name: t.detach().cpu().numpy() if isinstance(t, Tensor) else t
        for name, t in data.items()
    }
    with path.open("xb") as file:
        np.savez(file, allow_pickle=False, **arrays)


def _load(path: Path, device: torch.device) -> Bindings:
    with np.load(path, allow_pickle=False) as archive:
        return {name: torch.from_numpy(archive[name]).to(device) for name in archive}


def _special(tensor: Tensor) -> dict[str, int]:
    return {
        "nan": int(torch.isnan(tensor).sum()),
        "positive_inf": int(torch.isposinf(tensor).sum()),
        "negative_inf": int(torch.isneginf(tensor).sum()),
    }


def _replay(args: argparse.Namespace) -> None:
    meta = _artifacts(args.graphs, args.model, {"plugin-fp16"})
    if dual_sha256(args.media) != MEDIA_SHA256:
        raise ValueError("Crossing media SHA-256 mismatch")
    device = torch.device("cuda:0")
    _init_trt_plugins(meta["variant"])
    bundles = read_engines(args.graphs, meta)
    expected = engine_plan_pins(bundles)
    if expected != json.loads(args.plan_sha256):
        raise ValueError("Qualification engine SHA-256 mismatch")
    runners = {key: TensorRTRunner(bundle, device) for key, bundle in bundles.items()}
    write_json_atomic(
        args.out / "original-frame-inspector.json", runners["frame"].inspect_layers()
    )
    detector = load_pinned(args.assets, args.model, 60000 / 1001)
    detector.reset(SeriesKey(CLIP, CAMERA))
    snapshots: list[int] = []
    checks: dict[str, Any] = {}
    error_message = None
    first_nonfinite = None
    source_frame = START

    def frame_stage(feed: Mapping[str, Tensor]) -> Bindings:
        result = {k: v.cpu() for k, v in runners["frame"](feed).items()}
        valid = ~result["query_mask"]
        counts = _special(result["logits"][valid])
        checks[str(source_frame)] = {
            "valid_queries": int(valid.sum()),
            "valid_logits": counts,
        }
        if any(counts.values()) or source_frame in args.sample_frames:
            _save(args.out / f"input-{source_frame}.npz", feed)
            _save(args.out / f"original-{source_frame}.npz", result)
            snapshots.append(source_frame)
        return result

    run: dict[str, Callable[[Mapping[str, Tensor]], Bindings]] = {"frame": frame_stage}
    if "memory" in runners:
        run["memory"] = lambda feed: {
            k: v.cpu() for k, v in runners["memory"](feed).items()
        }
    bind_host(detector, run, meta["capacity"], "trt16")
    for source_frame, frame in _frames(args.media):
        try:
            detector.step(frame, source_frame)
        except ValueError as error:
            if not any(
                checks.get(str(source_frame), {}).get("valid_logits", {}).values()
            ):
                raise
            first_nonfinite = source_frame
            error_message = str(error)
            break
    write_json_atomic(
        args.out / "baseline.json",
        {
            "model": args.model,
            "execution_head": _head(),
            "media_sha256": MEDIA_SHA256,
            "engine_plans": expected,
            "snapshots": snapshots,
            "capacity": meta["capacity"],
            "first_nonfinite_source_frame": first_nonfinite,
            "exception": error_message,
            "checks": checks,
        },
    )


def _tap_nodes(graph: Any, model: str) -> list[dict[str, Any]]:
    found = []
    for node in graph.node:
        name = node.name
        if not name.startswith(("/encoder/", "/decoder/", "/model/transformer/")):
            continue
        if node.op_type == PLUGIN:
            kind = "sampling"
        elif node.op_type == "LayerNormalization" and "/layers." in name:
            kind = "norm"
        elif (
            model == "taq-motr-mix"
            and DECODER.search(name)
            and node.op_type == "MatMul"
        ):
            # Include standalone QK and value products, plus projection/FFN
            # products. Native hooks observe the surrounding norms and MSDA.
            kind = "matmul"
        else:
            continue
        found.append(
            {
                "tensor": node.output[0],
                "node": name,
                "kind": kind,
                "module": name.rsplit("/", 1)[0].lstrip("/").replace("/", "."),
            }
        )
    if not found or len({x["tensor"] for x in found}) != len(found):
        raise ValueError("Model has no unique diagnostic taps")
    return found


def _tapped_model(source: Path, target: Path, model: str) -> list[dict[str, Any]]:
    onnx = import_module("onnx")
    proto = onnx.load(source)
    graph = proto.graph
    info = {value.name: value for value in (*graph.value_info, *graph.output)}
    taps = _tap_nodes(graph, model)
    exported = {value.name for value in graph.output}
    for tap in taps:
        name = tap["tensor"]
        if name not in info or not info[name].type.HasField("tensor_type"):
            raise ValueError(f"Missing ONNX tensor metadata for {name}")
        if name not in exported:
            graph.output.append(info[name])
    onnx.checker.check_model(proto)
    onnx.save_model(proto, target)
    return taps


def _build(args: argparse.Namespace) -> None:
    source = args.graphs / "frame" / ONNX_FILE
    directory = args.out / "tapped-frame"
    taps: list[dict[str, Any]] = []

    def write(path: Path) -> None:
        taps.extend(_tapped_model(source, path, args.model))

    export_bundle(
        directory,
        model=f"{args.model}/diagnostic-frame",
        settings={"precision_changed": False},
        sources={"qualification_onnx": source},
        export=write,
    )
    write_json_atomic(args.out / "taps.json", taps)
    export = ExportManifest.model_validate_json(
        (directory / EXPORT_MANIFEST).read_bytes()
    )
    profiles = {
        key: InputProfile(minimum=spec.shape, optimum=spec.shape, maximum=spec.shape)
        for key, spec in export.inputs.items()
    }
    environment: dict[str, object] = {}
    memory: dict[str, object] = {}
    started = perf_counter()
    with (
        _cuda_measurements("cuda:0", environment) as cuda,
        sampled_device_peak(cuda, memory),
    ):
        _init_trt_plugins("plugin-fp16")
        result = build_bundle(
            directory,
            profiles,
            device=cuda.device,
            workspace_bytes=1024**3,
            detailed_profiling=True,
        )
        cuda.synchronize()
    write_json_atomic(
        args.out / "tapped-build.json",
        {
            "execution_head": _head(),
            "diagnostic_only": True,
            "precision_changed": False,
            "plan_sha256": result.plan_sha256,
            "wall_seconds": perf_counter() - started,
            "environment": environment,
            "memory": memory,
        },
    )


def _sample(tensor: Tensor) -> tuple[dict[str, Any], np.ndarray]:
    flat = tensor.detach().reshape(-1)
    size = flat.numel()
    stride = max(1, (size + SAMPLE_LIMIT - 1) // SAMPLE_LIMIT)
    sample = flat[::stride].float().cpu().numpy()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "elements": size,
        "sample_stride": stride,
        **_special(flat),
    }, sample


def _compare(first: np.ndarray, second: np.ndarray) -> dict[str, Any]:
    if first.shape != second.shape:
        raise ValueError("Diagnostic samples have different shapes")
    comparable = np.isfinite(first) & np.isfinite(second)
    b, a = second[comparable].astype(np.float64), first[comparable].astype(np.float64)
    absolute = np.abs(b - a)
    return {
        "finite_pairs": int(comparable.sum()),
        "sample_abs_max": float(absolute.max()) if absolute.size else None,
        "sample_abs_p95": float(np.percentile(absolute, 95)) if absolute.size else None,
        "sample_rel_l2": float(np.linalg.norm(absolute))
        / max(float(np.linalg.norm(a)), 1e-12)
        if absolute.size
        else None,
    }


def _collect_trt(args: argparse.Namespace) -> None:
    baseline = json.loads((args.out / "baseline.json").read_text())
    taps = json.loads((args.out / "taps.json").read_text())
    _init_trt_plugins("plugin-fp16")
    device = torch.device("cuda:0")
    runner = TensorRTRunner(EngineBundle.read(args.out / "tapped-frame"), device)
    write_json_atomic(args.out / "tapped-frame-inspector.json", runner.inspect_layers())
    stats = {}
    for frame in baseline["snapshots"]:
        feed = _load(args.out / f"input-{frame}.npz", device)
        original = _load(args.out / f"original-{frame}.npz", device)
        observed = runner(feed)
        native = {}
        for name, tensor in original.items():
            a, b = tensor.cpu().numpy(), observed[name].cpu().numpy()
            native[name] = {
                "equal_including_nan": bool(np.array_equal(a, b, equal_nan=True)),
                **_compare(a, b),
            }
        arrays = {}
        stages = {}
        for tap in taps:
            name = tap["tensor"]
            stages[name], arrays[name] = _sample(observed[name])
        _save(args.out / f"tapped-{frame}.npz", arrays)
        stats[str(frame)] = {"original_plan_outputs": native, "tensors": stages}
        del feed, original, observed
    write_json_atomic(args.out / "tapped-trt.json", stats)


@contextmanager
def _torch_hooks(
    graph: nn.Module,
    taps: list[dict[str, Any]],
    ops: Any,
    measurements: dict[str, tuple[dict[str, Any], np.ndarray]],
) -> Iterator[None]:
    modules = dict(graph.named_modules())
    active: list[str] = []
    original = ops.MSDeformAttnFunction.apply

    def msda(value: Tensor, *args: Any) -> Tensor:
        sampled: Tensor = original(value, *args)
        measurements[active[-1]] = _sample(
            sampled.unflatten(-1, (value.shape[-2], value.shape[-1]))
        )
        return sampled

    def start(name: str, _module: nn.Module, _inputs: tuple[Any, ...]) -> None:
        active.append(name)

    def finish(_module: nn.Module, _inputs: tuple[Any, ...], _output: Any) -> None:
        active.pop()

    def norm(
        name: str, _module: nn.Module, _inputs: tuple[Any, ...], output: Tensor
    ) -> None:
        measurements[name] = _sample(output)

    with ExitStack() as lifetime:
        lifetime.enter_context(
            patch.object(ops.MSDeformAttnFunction, "apply", staticmethod(msda))
        )
        for tap in taps:
            if tap["kind"] == "matmul":
                continue
            layer = modules[tap["module"]]
            if tap["kind"] == "sampling":
                lifetime.callback(
                    layer.register_forward_pre_hook(
                        partial(start, tap["tensor"])
                    ).remove
                )
                lifetime.callback(layer.register_forward_hook(finish).remove)
            else:
                lifetime.callback(
                    layer.register_forward_hook(partial(norm, tap["tensor"])).remove
                )
        yield


def _collect_torch(args: argparse.Namespace) -> None:
    baseline = json.loads((args.out / "baseline.json").read_text())
    taps = json.loads((args.out / "taps.json").read_text())
    trt_results = json.loads((args.out / "tapped-trt.json").read_text())
    device = torch.device("cuda:0")
    detector = load_pinned(args.assets, args.model, 60000 / 1001, device=str(device))
    upstream, _, _ = model_paths(args.assets, args.model)
    _, graph, names, outputs, ops = next(
        learned_graphs(detector, upstream, baseline["capacity"])
    )
    graph.to(device).eval()
    results: dict[str, Any] = {}
    for frame in baseline["snapshots"]:
        feed = _load(args.out / f"input-{frame}.npz", device)
        original = _load(args.out / f"original-{frame}.npz", torch.device("cpu"))
        with np.load(args.out / f"tapped-{frame}.npz", allow_pickle=False) as archive:
            trt_arrays = dict(archive.items())
        results[str(frame)] = {}
        reference_samples: dict[str, np.ndarray] = {}
        for precision in ("pt32", "pt16"):
            samples: dict[str, tuple[dict[str, Any], np.ndarray]] = {}
            with ExitStack() as lifetime:
                lifetime.enter_context(torch.no_grad())
                lifetime.enter_context(
                    torch.autocast(
                        "cuda", dtype=torch.float16, enabled=precision == "pt16"
                    )
                )
                lifetime.enter_context(_torch_hooks(graph, taps, ops, samples))
                if args.model == "taq-motr-mix":
                    # Keep the padded diagnostic's learned memory update in
                    # FP32, matching the native adapter's AMP boundary.
                    _disable_autocast(graph.memory, lifetime)
                values = graph(*(feed[name] for name in names))
            measurements = {}
            for name, (stats, sample) in samples.items():
                trt_stats = trt_results[str(frame)]["tensors"][name]
                if stats["shape"] != trt_stats["shape"]:
                    raise ValueError(f"Unexpected eager tensor shape for {name}")
                measurements[name] = {
                    "native": stats,
                    "trt": trt_stats,
                    "vs_trt": _compare(sample, trt_arrays[name]),
                }
                if precision == "pt32":
                    reference_samples[name] = sample
                else:
                    measurements[name]["pt32_vs_pt16"] = _compare(
                        reference_samples[name], sample
                    )
            with torch.no_grad():
                final = {}
                for name, value in zip(outputs, values, strict=True):
                    a, b = value.float().cpu().numpy(), original[name].float().numpy()
                    final[name] = {**_compare(a, b), "native": _special(value)}
            results[str(frame)][precision] = {
                "taps": measurements,
                "baseline_plan_outputs": final,
            }
            del values
        write_json_atomic(args.out / "layer-comparison.json", results)


def _disable_autocast(module: nn.Module, stack: ExitStack) -> None:
    forward = module.forward

    def float32(*args: Any, **kwargs: Any) -> Any:
        with torch.autocast("cuda", enabled=False):
            return forward(*args, **kwargs)

    stack.enter_context(patch.object(module, "forward", float32))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replay", "build", "trt", "torch"))
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--sample-frames", nargs="+", type=int, required=True)
    args = parser.parse_args()
    print(f"Starting {args.model} {args.stage}", flush=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    stage = {
        "replay": _replay,
        "build": _build,
        "trt": _collect_trt,
        "torch": _collect_torch,
    }
    stage[args.stage](args)


if __name__ == "__main__":
    main()

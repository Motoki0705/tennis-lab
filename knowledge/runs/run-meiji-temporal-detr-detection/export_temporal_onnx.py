"""Produce private ONNX artifacts for the pinned temporal detection adapters."""

from __future__ import annotations

import argparse
import os
import tempfile
from collections.abc import Callable
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
from memotr import ASSETS as ME_PINS
from memotr import load_detector as load_me
from msda import PinnedAssets
from taq_motr import ASSETS as TAQ_PINS
from taq_motr import load_detector as load_taq
from temporal_onnx import (
    CAPACITY,
    HW,
    PLUGIN,
    Detector,
    graph_inputs,
    learned_graphs,
    sampling,
)
from torch import Tensor, nn

from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic
from src.utils.models.tensorrt_artifacts import ONNX_FILE
from src.utils.models.tensorrt_build import export_bundle

MODELS: dict[str, tuple[Callable[..., Detector], str, str, PinnedAssets]] = {
    "taq-motr-mix": (load_taq, "TAQ-MOTR", "TAQ_MOTR_SportMOT.pth", TAQ_PINS),
    "memotr": (load_me, "MeMOTR", "memotr_sportsmot.pth", ME_PINS),
}
VARIANTS = ("grid-fp32", "grid-fp16", "plugin-fp16")
EXPORT_RECEIPT = "export-receipt.json"


def model_paths(assets: Path, model: str) -> tuple[Path, Path, PinnedAssets]:
    _, checkout, checkpoint, pins = MODELS[model]
    return assets / checkout, assets / "checkpoints" / checkpoint, pins


def load_pinned(
    assets: Path, model: str, fps: float, *, backend: str = "pt32", device: str = "cpu"
) -> Detector:
    upstream, weights, _ = model_paths(assets, model)
    loader: Callable[..., Detector] = MODELS[model][0]
    return loader(
        upstream=upstream,
        weights=weights,
        input_fps=fps,
        backend=backend,
        device=device,
    )


def export_graph(
    graph: nn.Module,
    inputs: tuple[Tensor, ...],
    input_names: tuple[str, ...],
    output_names: tuple[str, ...],
    ops: Any,
    plugin: bool,
    path: Path,
) -> None:
    fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad(), sampling(ops, plugin):
            torch.onnx.export(
                graph.eval(),
                inputs,
                str(path),
                input_names=list(input_names),
                output_names=list(output_names),
                opset_version=19,
                dynamo=False,
            )
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)


def _preserve_float32_edges(
    graph: Any,
    scopes: dict[str, str],
    original_names: set[str],
    data_types: dict[str, int],
    float_types: Any,
) -> dict[str, int]:
    """Bypass converter-added downcast/upcast pairs inside a selected layer."""
    producers = {out: node for node in graph.node for out in node.output if out}

    def injected_cast(node: Any, dtype: int) -> bool:
        return (
            node.op_type == "Cast"
            and node.name not in original_names
            and any(attr.name == "to" and attr.i == dtype for attr in node.attribute)
        )

    counts = dict.fromkeys(scopes.values(), 0)
    for node in graph.node:
        scope = scopes.get(node.name)
        if scope is None:
            continue
        for position, source in enumerate(node.input):
            up = producers.get(source)
            if up is None or not injected_cast(up, float_types.FLOAT):
                continue
            down = producers.get(up.input[0])
            if down is None or not injected_cast(down, float_types.FLOAT16):
                continue
            original = producers.get(down.input[0])
            if (
                original is not None
                and scopes.get(original.name) == scope
                and data_types.get(down.input[0]) == float_types.FLOAT
            ):
                node.input[position] = down.input[0]
                counts[scope] += 1
    return counts


def type_frame_fp16(
    source: Path, target: Path, fp32_regions: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Lower only image/decoder Conv and linear compute to FP16."""
    onnx = import_module("onnx")
    converter = import_module("onnxruntime.transformers.float16")
    sort = import_module(
        "onnxruntime.transformers.onnx_model"
    ).OnnxModel.graph_topological_sort
    proto = onnx.load(source)
    fast_ops = {"Conv", "Gemm", "MatMul"}
    if any(
        not scope.startswith("/") or not scope.endswith("/") for scope in fp32_regions
    ):
        raise ValueError("FP32 regions must be complete ONNX node-scope prefixes")
    if len(set(fp32_regions)) != len(fp32_regions):
        raise ValueError("FP32 regions must be unique")
    if any(a.startswith(b) for a in fp32_regions for b in fp32_regions if a != b):
        raise ValueError("FP32 regions must not overlap")
    original_names = {node.name for node in proto.graph.node}
    scopes = {
        name: scope
        for name in original_names
        for scope in fp32_regions
        if name.startswith(scope)
    }
    if set(scopes.values()) != set(fp32_regions):
        raise ValueError("A requested FP32 region has no matching ONNX operators")
    promoted = {
        node.name
        for node in proto.graph.node
        if node.op_type in fast_ops and node.name in scopes
    }
    allowed = {
        node.name
        for node in proto.graph.node
        if node.op_type in fast_ops and not node.name.startswith("/memory/")
    } - promoted
    if not allowed:
        raise ValueError("Expected named image/decoder operators for FP16")
    converted = converter.convert_float_to_float16(
        proto,
        keep_io_types=True,
        op_block_list=sorted({node.op_type for node in proto.graph.node} - fast_ops),
        node_block_list=[
            node.name
            for node in proto.graph.node
            if node.op_type in fast_ops and node.name not in allowed
        ],
    )
    graph = converted.graph
    # ORT's converter can emit the same FP32 cast once per blocked consumer.
    # Keep just one writer only when those cast definitions are byte-identical.
    writers: dict[str, Any] = {}
    kept = []
    for node in graph.node:
        for output in filter(None, node.output):
            if output in writers:
                if (
                    node.op_type != "Cast"
                    or len(node.output) != 1
                    or writers[output] != node
                ):
                    raise ValueError(
                        f"Conflicting producers for typed ONNX tensor {output}"
                    )
                break
        else:
            kept.append(node)
            writers.update((output, node) for output in filter(None, node.output))
    del graph.node[:]
    graph.node.extend(kept)
    float_types = onnx.TensorProto
    data_types = {
        row.name: row.type.tensor_type.elem_type
        for row in (*graph.input, *graph.output, *graph.value_info)
    }
    data_types.update({tensor.name: tensor.data_type for tensor in graph.initializer})
    bypassed = _preserve_float32_edges(
        graph, scopes, original_names, data_types, float_types
    )
    for node in graph.node:
        inputs = tuple(data_types.get(name) for name in node.input if name)
        if node.name in allowed and set(inputs) != {float_types.FLOAT16}:
            raise ValueError(f"TensorRT compute did not lower to FP16: {node.name}")
        if node.name in promoted and (
            set(inputs) != {float_types.FLOAT}
            or any(data_types.get(out) != float_types.FLOAT for out in node.output)
        ):
            raise ValueError(
                f"Selected TensorRT compute did not retain FP32: {node.name}"
            )
        if node.op_type == PLUGIN and inputs != (
            float_types.FLOAT,
            float_types.INT32,
            float_types.INT32,
            float_types.FLOAT,
            float_types.FLOAT,
        ):
            raise ValueError(f"Incorrect TensorRT MSDA v2 input ABI: {node.name}")
    sort(converted.graph)
    onnx.save_model(converted, target)
    return {
        "regions": list(fp32_regions),
        "compute_nodes": sorted(promoted),
        "removed_roundtrips_by_region": bypassed,
    }


def export_typed_frame(
    write: Callable[[Path], None],
    target: Path,
    fp32_regions: tuple[str, ...],
    precision: dict[str, Any],
) -> None:
    with tempfile.TemporaryDirectory(prefix=".fp32-", dir=target.parent) as stage:
        source = Path(stage) / ONNX_FILE
        write(source)
        precision.update(type_frame_fp16(source, target, fp32_regions))


def export_models(
    assets: Path,
    root: Path,
    model: str,
    variants: list[str],
    capacity: int,
    fp32_regions: tuple[str, ...] = (),
) -> None:
    if capacity < 1 or len(set(variants)) != len(variants):
        raise ValueError("Capacity must be positive and export variants unique")
    if fp32_regions and variants != ["plugin-fp16"]:
        raise ValueError("Targeted precision trials use the pinned plugin-fp16 route")
    detector = load_pinned(assets, model, fps=60000 / 1001)
    upstream, weights, pins = model_paths(assets, model)
    onnx = import_module("onnx")
    for variant in variants:
        plugin = variant.startswith("plugin")
        fp16 = variant.endswith("fp16")
        directory = root / model / variant
        directory.mkdir(parents=True, mode=0o700, exist_ok=False)
        graphs: dict[str, Any] = {}
        for name, graph, inputs, outputs, ops in learned_graphs(
            detector, upstream, capacity
        ):
            stage = directory / name
            example = graph_inputs(inputs, model, capacity, detector.model.hidden_dim)
            precision: dict[str, Any] = {}

            write = partial(export_graph, graph, example, inputs, outputs, ops, plugin)
            print(f"Exporting {model}/{variant}/{name}", flush=True)
            path = stage / ONNX_FILE
            if fp16:
                export_bundle(
                    stage,
                    model=f"{model}/{name}",
                    settings={
                        "variant": variant,
                        "capacity": capacity,
                        "input_hw": list(HW[model]),
                        "opset": 19,
                        "msda": "float32",
                        "memory": "float32",
                        "fp16_ops": ["Conv", "Gemm", "MatMul"]
                        if name == "frame"
                        else [],
                    },
                    sources={"weights": weights, "config": upstream / pins.config_path},
                    export=partial(
                        export_typed_frame,
                        write,
                        fp32_regions=fp32_regions,
                        precision=precision,
                    )
                    if name == "frame"
                    else write,
                )
            else:
                stage.mkdir()
                write(path)
                onnx.checker.check_model(str(path))
            proto = onnx.load(path, load_external_data=False)
            nodes = [n for n in proto.graph.node if n.op_type in {PLUGIN, "GridSample"}]
            expected = PLUGIN if plugin else "GridSample"
            if name == "frame" and (
                not nodes or any(node.op_type != expected for node in nodes)
            ):
                raise RuntimeError(f"Graph does not exclusively use {expected}: {path}")
            actual_inputs = tuple(i.name for i in proto.graph.input)
            actual_outputs = tuple(o.name for o in proto.graph.output)
            if actual_inputs != inputs or actual_outputs != outputs:
                raise RuntimeError(f"Unexpected ONNX bindings in {path}")
            files = [path, *stage.glob(f"{ONNX_FILE}.data")]
            graphs[name] = {
                "files": {p.name: dual_sha256(p) for p in files},
                "sampling": expected if nodes else None,
                "sampling_nodes": len(nodes),
                "inputs": list(inputs),
                "outputs": list(outputs),
                "bytes": sum(p.stat().st_size for p in files),
                **(
                    {"fp32_trial": precision}
                    if fp32_regions and name == "frame"
                    else {}
                ),
            }
            del proto
        write_json_atomic(
            directory / EXPORT_RECEIPT,
            {
                "model": model,
                "variant": variant,
                "capacity": capacity,
                "input_hw": list(HW[model]),
                "assets": pins.describe(),
                "graphs": graphs,
                "torch_version": str(torch.__version__),
                "onnx_version": onnx.__version__,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--variant", choices=VARIANTS, nargs="+", required=True)
    parser.add_argument("--capacity", type=int, default=CAPACITY)
    parser.add_argument("--fp32-region", action="append", default=[])
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    export_models(
        args.assets,
        args.out,
        args.model,
        args.variant,
        args.capacity,
        tuple(args.fp32_region),
    )


if __name__ == "__main__":
    main()

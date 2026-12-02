"""Exercise the graph boundary with small tensors and public runtime dependencies."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from export_temporal_onnx import export_graph, type_frame_fp16
from temporal_onnx import (
    MEMORY_INPUTS,
    MEMORY_OUTPUTS,
    PLUGIN,
    TrackMemory,
    _require_mask,
    padded_tracks,
)
from torch import Tensor, nn


class _Tracks:
    def __init__(self, count: int) -> None:
        self.query_embed = torch.arange(count * 4, dtype=torch.float32).view(count, 4)
        self.ref_pts = self.query_embed + 1

    def __len__(self) -> int:
        return len(self.query_embed)


def test_fixed_track_capacity_preserves_compact_order_and_rejects_overflow() -> None:
    """A host would reassign IDs if graph packing reordered or silently lost a row."""
    active, count = padded_tracks(_Tracks(2), ("query_embed", "ref_pts"), capacity=3)
    assert count == 2 and active["valid"].tolist() == [True, True, False]
    torch.testing.assert_close(active["query_embed"][:2], _Tracks(2).query_embed)
    reset, count = padded_tracks(_Tracks(0), ("query_embed", "ref_pts"), capacity=3)
    assert count == 0 and not reset["valid"].any()
    assert not reset["ref_pts"].any() and reset["ref_pts"].shape == (3, 4)
    with pytest.raises(ValueError, match="exceeds fixed graph capacity"):
        padded_tracks(_Tracks(4), ("query_embed", "ref_pts"), capacity=3)


def test_returned_decoder_mask_never_admits_padded_track_queries() -> None:
    """The fixed output row stride must agree with the native ID list on each step."""
    _require_mask(torch.tensor([[False, False, False, True, True]]), 2, 1, 3)
    _require_mask(torch.tensor([[False, False, True, True, True]]), 2, 0, 3)
    with pytest.raises(ValueError, match="carried track slots"):
        _require_mask(torch.tensor([[False, False, True, False, True]]), 2, 1, 3)


def _ops() -> Any:
    def reference(
        value: Tensor, shape: Any, locations: Tensor, weights: Tensor
    ) -> Tensor:
        assert shape == [(2, 2)]
        image = value.reshape(1, 2, 2, 4).permute(0, 3, 1, 2)
        grid = locations.reshape(1, 1, 2, 2) * 2 - 1
        return nn.functional.grid_sample(image, grid, align_corners=False).reshape(
            4, 2
        ).T[None] * weights.reshape(1, 2, 1)

    return SimpleNamespace(
        ms_deform_attn_core_pytorch=reference,
        MSDeformAttnFunction=type("Sample", (), {"apply": staticmethod(reference)}),
    )


def test_grid_sample_and_plugin_have_distinct_onnx_paths(tmp_path: Path) -> None:
    """The plugin artifact must carry v2 geometry inputs and exclude GridSample."""
    onnx = pytest.importorskip("onnx")
    ops = _ops()

    class Sample(nn.Module):
        def forward(self, value: Tensor, locations: Tensor, weights: Tensor) -> Tensor:
            result: Tensor = ops.MSDeformAttnFunction.apply(
                value, torch.tensor([[2, 2]]), torch.tensor([0]), locations, weights, 1
            )
            return result

    graph = Sample()
    inputs = (
        torch.ones((1, 4, 1, 4)),
        torch.full((1, 2, 1, 1, 1, 2), 0.5),
        torch.ones((1, 2, 1, 1, 1)),
    )
    for op in ("GridSample", PLUGIN):
        path = tmp_path / f"{op}.onnx"
        export_graph(
            graph,
            inputs,
            ("value", "locations", "weights"),
            ("result",),
            ops,
            op == PLUGIN,
            path,
        )
        onnx.checker.check_model(str(path))
        proto = onnx.load(path)
        sampling = [n for n in proto.graph.node if n.op_type in {"GridSample", PLUGIN}]
        assert len(sampling) == 1 and sampling[0].op_type == op
        if op == PLUGIN:
            assert sampling[0].domain == "trt" and len(sampling[0].input) == 5
            assert {a.name: a.s for a in sampling[0].attribute} == {
                "plugin_version": b"2"
            }


def test_typed_fp16_preserves_sampling_and_float32_io(tmp_path: Path) -> None:
    """FP16 tensor-core operators cannot downcast the sampler's five bindings."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    ops = _ops()

    class ProjectSample(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def forward(self, value: Tensor, locations: Tensor, weights: Tensor) -> Tensor:
            sample: Tensor = ops.MSDeformAttnFunction.apply(
                self.proj(value),
                torch.tensor([[2, 2]]),
                torch.tensor([0]),
                locations,
                weights,
                1,
            )
            return sample

    path = tmp_path / "source.onnx"
    typed = tmp_path / "typed.onnx"
    export_graph(
        ProjectSample(),
        (
            torch.ones((1, 4, 1, 4)),
            torch.full((1, 2, 1, 1, 1, 2), 0.5),
            torch.ones((1, 2, 1, 1, 1)),
        ),
        ("value", "locations", "weights"),
        ("result",),
        ops,
        True,
        path,
    )
    type_frame_fp16(path, typed)
    onnx.checker.check_model(str(typed))
    graph = onnx.load(typed).graph
    assert all(
        spec.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
        for spec in (*graph.input, *graph.output)
    )
    assert any(
        weight.data_type == onnx.TensorProto.FLOAT16 for weight in graph.initializer
    )
    assert sum(node.op_type == PLUGIN for node in graph.node) == 1


def test_targeted_fp32_keeps_layer_edges_and_leaves_other_compute_fp16(
    tmp_path: Path,
) -> None:
    """The override covers precision between operators in that layer only."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    helper = onnx.helper
    f32 = onnx.TensorProto.FLOAT
    f16 = onnx.TensorProto.FLOAT16
    graph = helper.make_graph(
        [
            helper.make_node(
                "MatMul", ["image", "weights"], ["projected"], name="/attention/MatMul"
            ),
            helper.make_node(
                "Add", ["projected", "bias"], ["attended"], name="/attention/Add"
            ),
            helper.make_node(
                "MatMul", ["attended", "head_weights"], ["output"], name="/head/MatMul"
            ),
        ],
        "test_fp32_attention",
        [helper.make_tensor_value_info("image", f32, [1, 2])],
        [helper.make_tensor_value_info("output", f32, [1, 2])],
        [
            helper.make_tensor("weights", f32, [2, 2], [1, 0, 0, 1]),
            helper.make_tensor("head_weights", f32, [2, 2], [1, 0, 0, 1]),
            helper.make_tensor("bias", f32, [2], [0.0002, 0.0003]),
        ],
    )
    source, target = tmp_path / "source.onnx", tmp_path / "typed.onnx"
    onnx.save_model(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)]), source
    )
    report = type_frame_fp16(source, target, ("/attention/",))
    onnx.checker.check_model(str(target), full_check=True)
    lowered = onnx.load(target).graph
    operators = {n.name: n for n in lowered.node}
    data_types = {
        item.name: item.type.tensor_type.elem_type
        for item in (*lowered.input, *lowered.output, *lowered.value_info)
    } | {item.name: item.data_type for item in lowered.initializer}
    assert report["compute_nodes"] == ["/attention/MatMul"]
    assert report["removed_roundtrips_by_region"]["/attention/"] >= 1
    assert (
        operators["/attention/Add"].input[0] == operators["/attention/MatMul"].output[0]
    )
    assert {data_types[i] for i in operators["/attention/MatMul"].input} == {f32}
    assert {data_types[i] for i in operators["/head/MatMul"].input} == {f16}


class _ToyMemory(nn.Module):
    hidden_dim = 4
    long_memory_lambda = 0.01

    def __init__(self) -> None:
        super().__init__()
        self.confidence_weight_net = nn.Sigmoid()
        self.short_memory_fusion = nn.Linear(8, 4, bias=False)
        self.query_pos_head = nn.Identity()
        self.memory_attn = nn.MultiheadAttention(4, 2, batch_first=True)
        self.memory_dropout = nn.Identity()
        self.memory_norm = nn.LayerNorm(4)
        self.memory_ffn = nn.Identity()
        self.query_feat_dropout = nn.Identity()
        self.query_feat_norm = nn.LayerNorm(4)
        self.query_feat_ffn = nn.Identity()


def test_memory_onnx_reuses_masks_after_empty_first_frame(tmp_path: Path) -> None:
    """An all-empty export example cannot erase future keys or refresh decisions."""
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    capacity = 4
    module = _ToyMemory().eval()
    position = lambda value, _: value  # noqa: E731
    full = TrackMemory(module, torch.logit, position, capacity)
    compact = TrackMemory(module, torch.logit, position, 2)
    rng = torch.Generator().manual_seed(350)
    state = tuple(
        torch.rand((capacity, 4), generator=rng) * 0.8 + 0.1 for _ in range(6)
    )
    empty = torch.zeros(capacity, dtype=torch.bool)
    refresh = torch.tensor([True, False, True, True])
    path = tmp_path / "memory.onnx"
    export_graph(
        full,
        (*state, empty, refresh),
        MEMORY_INPUTS,
        MEMORY_OUTPUTS,
        _ops(),
        False,
        path,
    )
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=settings, providers=["CPUExecutionProvider"]
    )
    for valid in (empty, torch.tensor([True, True, False, False])):
        inputs = dict(zip(MEMORY_INPUTS, (*state, valid, refresh), strict=True))
        observed = session.run(
            list(MEMORY_OUTPUTS),
            {key: tensor.numpy() for key, tensor in inputs.items()},
        )
        for original, updated in zip(state[:4], observed, strict=True):
            assert np.isfinite(updated).all()
            np.testing.assert_array_equal(
                updated[~(valid & refresh).numpy()],
                original[~(valid & refresh)].numpy(),
            )
        if valid.any():
            with torch.no_grad():
                expected = compact(*(s[:2] for s in state), valid[:2], refresh[:2])
            for first, second in zip(expected, observed, strict=True):
                np.testing.assert_allclose(
                    second[:2], first.numpy(), rtol=1e-5, atol=1e-6
                )

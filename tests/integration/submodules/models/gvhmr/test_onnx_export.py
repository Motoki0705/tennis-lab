"""Compare exported GVHMR graphs under the real CPU ONNX runtime."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.submodules.models.gvhmr import onnx_export
from src.submodules.models.gvhmr.tensorrt_validation import (
    probe_inputs,
    verify_bit_equal,
    verify_outputs,
)
from src.submodules.vendor.gvhmr.network.relative_transformer import NetworkEncoderRoPE


def test_mask_export_keeps_dynamic_people_and_finite_additive_mask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(871)
    network = NetworkEncoderRoPE(num_layers=1, latent_dim=32, num_heads=2)
    # Activate the block so changes in attention reach observable outputs.
    network.blocks[0].gate_msa.data.fill_(1)
    checkpoint, path = tmp_path / "weights.pt", tmp_path / "model.onnx"
    torch.save(
        {
            "state_dict": {
                f"pipeline.denoiser3d.{k}": v for k, v in network.state_dict().items()
            }
        },
        checkpoint,
    )
    monkeypatch.setattr(onnx_export, "NetworkEncoderRoPE", lambda: network)
    onnx_export.export_gvhmr_onnx(checkpoint, path, keep_mask_reference=True)
    reference = path.with_name(onnx_export.MASK_REFERENCE_FILE)
    before, graph = onnx.load(reference).graph, onnx.load(path).graph
    predecessors = {out: node for node in before.node for out in node.output}
    softmax = next(n for n in before.node if n.op_type == "Softmax")
    padding = predecessors[softmax.input[0]]
    local = predecessors[padding.input[2]]
    original_masks = {padding.name, local.name}
    assert {n.name for n in graph.node if n.op_type == "Add"} >= original_masks
    biases = [
        n for n in graph.node if n.name.endswith("/Bias") and n.op_type == "Where"
    ]
    assert len(biases) == 2
    fills = {
        item.name: onnx.numpy_helper.to_array(item)
        for item in graph.initializer
        if item.name.startswith("__attention_mask")
    }
    assert all(
        fills[n.input[1]].dtype == np.float16
        and fills[n.input[1]].item() == -32768.0
        and fills[n.input[2]].item() == 0.0
        for n in biases
    )
    assert {n.name for n in graph.node if n.op_type == "Where" and n not in biases} == {
        n.name for n in before.node if n.op_type == "Where"
    } - original_masks

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    sessions = [
        ort.InferenceSession(str(file), sess_options=options, providers=providers)
        for file in (reference, path)
    ]
    for batch, frames in ((1, 2), (2, 121), (3, 177)):
        values = []
        for session in sessions:
            actual = dict(
                zip(
                    (out.name for out in session.get_outputs()),
                    session.run(None, probe_inputs(batch, frames)),
                    strict=True,
                )
            )
            verify_outputs(actual, batch=batch, frames=frames)
            values.append(actual)
        verify_bit_equal(*values)

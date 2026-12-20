"""Exercise the actual mask rewrite without exporting a trained transformer."""

import numpy as np
import onnx
from onnx import helper, numpy_helper

from src.submodules.models.gvhmr.onnx_attention import rewrite_attention_masks


def test_both_masks_add_finite_fp16_bias_only_at_masked_scores(tmp_path):
    scope = "/network/blocks.0/attn/"
    nodes = [
        helper.make_node("Div", ["logits", "scale"], ["scaled"], name=scope + "Div")
    ]
    score = "scaled"
    for key in ("local", "padding"):
        nodes.extend(
            [
                helper.make_node("Reshape", [key, "shape"], [key + "_flat"]),
                helper.make_node("Expand", [key + "_flat", "shape"], [key + "_wide"]),
                helper.make_node(
                    "Cast", [key + "_wide"], [key + "_bool"], to=onnx.TensorProto.BOOL
                ),
                helper.make_node(
                    "Where",
                    [key + "_bool", "fill", score],
                    [key + "_scores"],
                    name=scope + key,
                ),
            ]
        )
        score = key + "_scores"
    nodes.append(
        helper.make_node("Softmax", [score], ["weights"], name=scope + "Softmax")
    )
    data = {
        "logits": np.array([4, 8, 2], np.float16),
        "scale": np.float16(2),
        "local": np.array([True, False, False]),
        "padding": np.array([False, False, True]),
        "shape": np.array([3], np.int64),
        "fill": np.float16(-np.inf),
    }
    graph = helper.make_graph(
        nodes,
        "attention",
        [],
        [helper.make_tensor_value_info("weights", onnx.TensorProto.FLOAT16, [3])],
        initializer=[
            numpy_helper.from_array(np.asarray(v), name=k) for k, v in data.items()
        ],
    )
    path = tmp_path / "attention.onnx"
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)]), path
    )
    rewrite_attention_masks(path, blocks=1)
    rewritten = onnx.load(path)
    onnx.checker.check_model(rewritten)
    params = {
        item.name: numpy_helper.to_array(item) for item in rewritten.graph.initializer
    }
    biases = [node for node in rewritten.graph.node if node.op_type == "Where"]
    assert [node.input[0] for node in biases] == ["local_flat", "padding_flat"]
    for node in biases:
        fill, zero = (params[k] for k in node.input[1:])
        assert fill.dtype == zero.dtype == np.float16
        assert fill.item() == -32768 and zero.item() == 0
    assert [
        (list(n.input), list(n.output))
        for n in rewritten.graph.node
        if n.op_type == "Add"
    ] == [
        (["scaled", "local_scores_finite_bias"], ["local_scores"]),
        (["local_scores", "padding_scores_finite_bias"], ["padding_scores"]),
    ]

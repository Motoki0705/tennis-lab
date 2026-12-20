"""Check the GVHMR production export and TensorRT evidence rules on CPU."""

from typing import Any

import numpy as np
import pytest

from src.submodules.models.gvhmr.tensorrt_validation import (
    verify_fp16_layers,
    verify_outputs,
)


def _layers() -> tuple[dict[str, Any], set[str]]:
    def half(*shape: int) -> dict[str, Any]:
        return {"Dimensions": shape, "Format/Datatype": "Half"}

    scope = "/network/blocks.0/attn/"
    qk, pv, small_k, dense = (scope + "MatMul", scope + "MatMul_1",
                               "/network/learned_pos_linear/MatMul", "/network/final_layer/MatMul")
    return {"Layers": [
        {"LayerType": "kgen", "Name": "attention", "TacticName": "_gemm_mha_v2_f16",
         "Metadata": f"[ONNX Layer: {qk}][ONNX Layer: {pv}]",
         "Inputs": [half(-1, 177, 64), half(-1, 64, 177), half(1, 1, -1, -1), half(-1, 1, 1, -1), half(-1, 177, 64)]},
        {"LayerType": "kgen", "Name": "projection", "TacticName": "__myl_SlicSlicMulMulAdd_x",
         "Metadata": f"[ONNX Layer: {small_k}]", "Inputs": [half(-1, 17, 2), half(32, 2)], "Outputs": [half(-1, 17, 32)]},
        {"LayerType": "gemm", "Name": "dense", "TacticName": "sm120_xmma_gemm_f16f16_f16f16_f32",
         "Metadata": f"[ONNX Layer: {dense}]", "Inputs": [half(-1, 512)]},
    ]}, {qk, pv, small_k, dense}


def test_layer_verifier_accounts_for_both_attention_matrix_products_and_k2() -> None:
    layers, operations = _layers()
    report = verify_fp16_layers(layers, operations, attention_blocks=1)
    assert report["fused_additive_attention"] == ["attention"]
    assert report["elementwise_small_k"] == ["projection"]
    assert set(report["fp16_operations"]) == operations


@pytest.mark.parametrize("fault", ["mask_dtype", "mask_shape", "projection_width", "fp32_gemm", "missing_layer"])
def test_layer_verifier_rejects_invalid_or_missing_fp16_evidence(fault: str) -> None:
    layers, expected = _layers()
    attention, projection, dense = layers["Layers"]
    if fault == "mask_dtype":
        attention["Inputs"][2]["Format/Datatype"] = "Bool"
    elif fault == "mask_shape":
        attention["Inputs"][3]["Dimensions"] = (-1, 2, 1, 177)
    elif fault == "projection_width":
        projection["Inputs"][0]["Dimensions"] = (-1, 17, 3)
    elif fault == "fp32_gemm":
        dense["TacticName"] = "sm120_xmma_gemm_f32f32_f32f32_f32"
    else:
        layers["Layers"].pop()
    with pytest.raises(ValueError, match="FP16"):
        verify_fp16_layers(layers, expected, attention_blocks=1)


def test_boundary_probe_rejects_a_single_nonfinite_prediction() -> None:
    outputs = {
        "pred_x": np.ones((2, 177, 151), dtype=np.float16),
        "pred_cam": np.ones((2, 177, 3), dtype=np.float16),
        "static_conf_logits": np.ones((2, 177, 6), dtype=np.float16),
        "mask_out": np.ones((2, 177), dtype=np.bool_),
        "length_out": np.array([177, 177], dtype=np.int64),
    }
    verify_outputs(outputs, batch=2, frames=177)
    outputs["pred_x"][1, -1, 1] = np.nan
    with pytest.raises(ValueError, match="pred_x at B=2, L=177.*non-finite"):
        verify_outputs(outputs, batch=2, frames=177)

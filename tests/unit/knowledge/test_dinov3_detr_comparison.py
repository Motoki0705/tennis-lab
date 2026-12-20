"""CPU contracts for the DINOv3 Plain-DETR experiment adapter."""

from __future__ import annotations

import os
import sys
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from torch import nn

from src.utils.inference_benchmark import Backend, ConditionUnavailable

with patch.object(sys, "dont_write_bytecode", True):
    adapter = import_module(
        "knowledge.runs.run-meiji-codetr-dinov3-detection.dinov3_detr"
    )


def test_aspect_ratio_rgb_and_patch_rounding() -> None:
    frame: NDArray[np.uint8] = np.full((30, 49, 3), (51, 102, 204), dtype=np.uint8)
    (pixels,), original, resized = adapter.prepare_images([frame], 48)

    assert adapter.resized_hw(1080, 1920) == (2048, 3648)
    assert pixels.shape == (3, 48, 80)
    assert original.tolist() == [[30, 49]]
    assert resized.tolist() == [[48, 80]]
    torch.testing.assert_close(
        pixels[:, 11, 65], torch.tensor([1.375546, -0.25, -0.915556])
    )
    with pytest.raises(ValueError, match="HWC BGR uint8"):
        adapter.prepare_images([frame.astype(np.float32)], 48)


def test_person_rows_preserve_order_scores_and_empty_shape() -> None:
    result = adapter.person_predictions(
        np.array(
            [[4, 7, 7, 9], [-2, 1, 12, 4], [2, 2, 2, 3], [2, 3, 4, 5]], np.float32
        ),
        np.array([0, 1, 1, 1]),
        np.array([0.99, 0.61, 0.55, 0.10], np.float32),
        6,
        10,
    )
    np.testing.assert_array_equal(result.boxes_xyxy, [[0, 1, 10, 4], [2, 3, 4, 5]])
    np.testing.assert_array_equal(result.scores, np.array([0.61, 0.10], np.float32))
    assert result.keypoints_xyc is None

    empty = adapter.person_predictions(
        np.array([[4, 1, 7, 5]], np.float32),
        np.array([2]),
        np.array([0.99]),
        6,
        10,
    )
    assert empty.boxes_xyxy.shape == (0, 4)
    assert empty.scores.shape == (0,)


@pytest.mark.parametrize("field", ["pred_logits", "pred_boxes"])
def test_detector_rejects_nonfinite_raw_rows_even_if_postprocessor_hides_them(
    field: str,
) -> None:
    class Model(nn.Module):
        def forward(self, pixels: list[torch.Tensor]) -> dict[str, torch.Tensor]:
            output = {
                "pred_logits": torch.zeros(1, 1, 91),
                "pred_boxes": torch.ones(1, 1, 4),
            }
            output[field][0, 0, 0] = -torch.inf
            return output

    class Postprocess(nn.Module):
        def forward(self, *_: object) -> list[dict[str, torch.Tensor]]:
            return []

    predict = adapter.Detector(
        Backend.PT32, torch.device("cpu"), Model(), Postprocess(), 48, 1
    )
    with pytest.raises(ValueError, match="Non-finite DINOv3 raw logits or boxes"):
        predict([np.zeros((31, 50, 3), np.uint8)])


def test_checkpoint_key_coverage_and_shared_aliases() -> None:
    tensor = torch.empty(2, device="meta")
    targets = {
        "decoder.proj": tensor,
        "proj": tensor,
        "query": torch.empty(3, device="meta"),
    }
    correct = {"decoder.proj": torch.ones(2), "query": torch.ones(3)}
    assert adapter.checkpoint_keys(targets, correct, "head") == (
        "decoder.proj",
        "query",
    )
    with pytest.raises(ValueError, match=r"Missing head checkpoint keys:.*query"):
        adapter.checkpoint_keys(targets, {"proj": correct["decoder.proj"]}, "head")
    with pytest.raises(ValueError, match=r"Unexpected head checkpoint keys:.*backbone"):
        adapter.checkpoint_keys(
            targets, correct | {"backbone.q": torch.ones(2)}, "head"
        )
    with pytest.raises(ValueError, match=r"Conflicting head checkpoint aliases:.*proj"):
        adapter.checkpoint_keys(targets, correct | {"proj": torch.zeros(2)}, "head")
    with pytest.raises(ValueError, match="Invalid head checkpoint tensor query"):
        adapter.checkpoint_keys(targets, correct | {"query": torch.ones(2)}, "head")


def test_assets_reject_short_sha_and_mismatched_full_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapter, "verify_upstream", lambda _: None)
    backbone = tmp_path / adapter.BACKBONE_FILE
    backbone.write_bytes(b"unrelated")
    head = tmp_path / adapter.HEAD_FILE
    with pytest.raises(ValueError, match="full SHA-256 beginning with a955f4ea"):
        adapter.Assets(tmp_path, backbone, head, "a955f4ea", "b0235ff7").verify()
    with pytest.raises(ValueError, match="DINOv3 weight SHA-256 mismatch"):
        adapter.Assets(
            tmp_path, backbone, head, "a955f4ea" + "0" * 56, "b0235ff7"
        ).verify()


def test_unavailable_conditions_reject_before_loading_model_or_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assets = adapter.Assets(tmp_path, tmp_path, tmp_path, "", "")
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _: (16 * 1024**3, 16 * 1024**3)
    )
    with pytest.raises(
        ConditionUnavailable, match=r"requires at least 17\.30 GiB.*14\.00 GiB"
    ):
        adapter.load_detector(
            assets, Backend.PT16, torch.device("cuda:0"), None, memory_limit_gib=14
        )
    with pytest.raises(
        ConditionUnavailable, match="requires a verified export, engine and parity"
    ):
        adapter.load_detector(assets, Backend.TRT16, torch.device("cuda:0"), tmp_path)


@pytest.fixture
def pinned_upstream() -> Path:
    path = os.environ.get("DINOV3_TEST_UPSTREAM", "")
    if not path:
        pytest.skip("Set DINOV3_TEST_UPSTREAM to run the pinned upstream's CPU fixture")
    root = Path(path)
    adapter.verify_upstream(root)
    return root


def build_small_detector(upstream: Path) -> Any:
    backbones = adapter.upstream_module(upstream, "models.vision_transformer")
    config = adapter.upstream_module(upstream, "eval.detection.config")
    detr = adapter.upstream_module(upstream, "eval.detection.models.detr")
    backbone = backbones.DinoVisionTransformer(
        patch_size=16, embed_dim=64, depth=4, num_heads=4, pos_embed_rope_dtype="fp32"
    )
    backbone.init_weights()
    settings = config.DetectionHeadConfig(
        hidden_dim=32,
        nheads=4,
        dim_feedforward=64,
        dec_layers=1,
        num_encoder_layers=1,
        num_queries_one2one=4,
        num_queries_one2many=4,
        topk=3,
        n_windows_sqrt=3,
        layers_to_use=[0, 1, 2, 3],
        proposal_in_stride=16,
        proposal_tgt_strides=[8, 16, 32, 64],
    )
    model = detr.build_model(backbone, settings)
    model.num_queries = 4
    model.transformer.two_stage_num_proposals = 4
    return adapter.ModelParts(
        model.eval(), detr.PostProcess(settings.topk, settings.reparam)
    )


@pytest.mark.local_data
def test_official_small_detector_loads_mmap_weights_and_restores_native_boxes(
    pinned_upstream: Path, tmp_path: Path
) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        eager = build_small_detector(pinned_upstream)
        with torch.device("meta"):
            streamed = build_small_detector(pinned_upstream)
    bb, head = eager.checkpoint_targets()
    backbone_file, head_file = tmp_path / "backbone.pth", tmp_path / "head.pth"
    torch.save(bb, backbone_file)
    torch.save({"model": head}, head_file)
    adapter.materialize(
        streamed,
        adapter.read_checkpoint(backbone_file, head=False),
        adapter.read_checkpoint(head_file, head=True),
        torch.device("cpu"),
        torch.float32,
    )
    torch.testing.assert_close(
        eager.detector.state_dict(), streamed.detector.state_dict(), rtol=0, atol=0
    )

    landscape: NDArray[np.uint8] = np.full((40, 100, 3), (0, 0, 255), np.uint8)
    portrait: NDArray[np.uint8] = np.zeros((68, 34, 3), np.uint8)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        predict = adapter.Detector(
            Backend.PT32,
            torch.device("cpu"),
            streamed.detector,
            streamed.postprocessor,
            96,
            4,
        )
        actual = predict([landscape, portrait])
        control = adapter.Detector(
            Backend.PT32,
            torch.device("cpu"),
            eager.detector,
            eager.postprocessor,
            96,
            4,
        )
        for restored, expected in zip(
            actual, control([landscape, portrait]), strict=True
        ):
            np.testing.assert_array_equal(restored.boxes_xyxy, expected.boxes_xyxy)
            np.testing.assert_array_equal(restored.scores, expected.scores)

        def inject_known_detections(
            model: nn.Module,
            inputs: tuple[list[torch.Tensor]],
            output: dict[str, torch.Tensor],
        ) -> dict[str, torch.Tensor]:
            # Keep the official forward above, then use known absolute resized-pixel boxes.
            batch = len(inputs[0])
            assert output["pred_logits"].shape == (batch, 4, 91)
            logits = torch.full((batch, 4, 91), -20.0)
            boxes = (
                torch.tensor([[235.0, 48.0, 40.0, 48.0]]).expand(batch, 4, 4).clone()
            )
            for index, pixels in enumerate(inputs[0]):
                logits[index, 0, 0] = 8.0
                logits[index, 1, 2] = 7.0
                logits[index, 2, 1 if pixels[0, 0, 0] > 0 else 3] = 0.0
                logits[index, 3, 1] = -2.0  # Outside the global top three.
            return {"pred_logits": logits, "pred_boxes": boxes}

        hook = streamed.detector.register_forward_hook(inject_known_detections)
        try:
            first, second = predict([landscape, portrait])
            reversed_second, reversed_first = predict([portrait, landscape])
        finally:
            hook.remove()
    finally:
        torch.set_num_threads(threads)

    np.testing.assert_allclose(
        first.boxes_xyxy, [[89.5833333, 10.0, 100.0, 30.0]], rtol=1e-6
    )
    np.testing.assert_array_equal(first.scores, [0.50])
    np.testing.assert_array_equal(reversed_first.boxes_xyxy, first.boxes_xyxy)
    assert second.boxes_xyxy.shape == reversed_second.boxes_xyxy.shape == (0, 4)

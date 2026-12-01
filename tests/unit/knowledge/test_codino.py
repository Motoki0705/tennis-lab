"""Test the Co-DINO comparison contract with CPU-only synthetic inputs."""

from __future__ import annotations

import json
import runpy
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

RUN = (
    Path(__file__).resolve().parents[3]
    / "knowledge/runs/run-meiji-codetr-dinov3-detection"
)


@pytest.fixture(scope="module")
def adapter():
    # Loading the run as a module must work with no upstream packages installed.
    before = sys.path.copy()
    cuda_initialized = torch.cuda.is_initialized()
    namespace = runpy.run_path(str(RUN / "codino.py"))
    assert sys.path == before
    assert torch.cuda.is_initialized() == cuda_initialized
    return SimpleNamespace(**namespace)


def _images() -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    first: NDArray[np.uint8] = np.full((5, 9, 3), (9, 55, 241), dtype=np.uint8)
    second: NDArray[np.uint8] = np.zeros((9, 3, 3), dtype=np.uint8)
    return first, second


def test_resize_keeps_aspect_and_normalizes_rgb_before_padding(adapter, monkeypatch):
    monkeypatch.setitem(adapter.preprocess.__globals__, "IMAGE_SCALE", (19, 11))

    pixels, sizes = adapter.preprocess(_images())

    assert pixels.shape == (2, 3, 32, 32)
    assert [size.resized_hw for size in sizes] == [(11, 19), (19, 6)]
    expected_rgb = torch.tensor([2.009162, -1.072829, -1.647582])
    torch.testing.assert_close(pixels[0, :, 10, 18], expected_rgb, atol=5e-5, rtol=0)
    torch.testing.assert_close(
        pixels[1, :, 18, 5],
        torch.tensor([-2.117904, -2.035714, -1.804444]),
        atol=5e-5,
        rtol=0,
    )
    assert not pixels[0, :, 11:, :].any()
    assert not pixels[1, :, :, 6:].any()


def test_full_detector_preserves_batch_order_and_native_person_boxes(
    adapter, monkeypatch
):
    monkeypatch.setitem(adapter.preprocess.__globals__, "IMAGE_SCALE", (19, 11))
    release = replace(adapter.RELEASES["codino-swin-l"], queries=3, max_per_image=3)

    def model(pixels, _geometry):
        logits = torch.full((2, 3, 80), -80.0)
        coords = torch.tensor(
            [
                [
                    [0.25, 0.25, 0.50, 0.50],
                    [0.90, 0.75, 0.40, 0.50],
                    [0.25, 0.25, 0.10, 0.10],
                ]
            ]
            * 2
        )
        for index, row in enumerate(pixels):
            if row[0, 0, 0] > 0:
                logits[index, 0, 0] = 3
                logits[index, 1, 0] = 2
                logits[index, 2, 1] = 4
                # The person from this query falls outside the global top three.
                logits[index, 2, 0] = 1
            else:
                logits[index, :, 1] = 5
        return logits, coords

    def nms(boxes, scores, labels, config):
        assert config == {"type": "soft_nms", "iou_threshold": 0.8}
        # Mark the second person to distinguish retained NMS scores from raw scores.
        decayed = scores.clone()
        decayed[2] *= 0.9
        return torch.cat((boxes, decayed[:, None]), dim=1), torch.arange(len(scores))

    detector = adapter.Detector(
        adapter.Backend.PT32, torch.device("cpu"), model, release, nms
    )
    two, empty = detector(_images())
    reversed_empty, reversed_two = detector(_images()[::-1])

    np.testing.assert_allclose(
        two.boxes_xyxy, [[0, 0, 4.5, 2.5], [6.3, 2.5, 9, 5]], atol=1e-6
    )
    np.testing.assert_allclose(two.scores, [0.952574, 0.792717], atol=1e-6)
    np.testing.assert_array_equal(two.boxes_xyxy, reversed_two.boxes_xyxy)
    np.testing.assert_array_equal(two.scores, reversed_two.scores)
    assert empty.boxes_xyxy.shape == reversed_empty.boxes_xyxy.shape == (0, 4)
    assert empty.scores.shape == (0,)
    assert two.keypoints_xyc is None
    assert detector([]) == []


@pytest.mark.parametrize("component", ["logits", "boxes"])
def test_nonfinite_raw_output_is_rejected_before_top_k_or_clipping(adapter, component):
    logits = torch.zeros((1, 1, 80))
    boxes = torch.zeros((1, 1, 4))
    if component == "logits":
        logits[0, 0, 3] = torch.nan
    else:
        boxes[0, 0, 0] = torch.inf
    release = replace(adapter.RELEASES["codino-swin-l"], queries=1)

    def nms(*_args):
        pytest.fail("Non-finite query output reached Soft-NMS")

    with pytest.raises(ValueError, match="Non-finite Co-DINO query output"):
        adapter._decode(
            (logits, boxes), [adapter.Geometry((5, 9), (11, 19))], release, nms
        )


def test_invalid_source_image_is_rejected_before_resize(adapter):
    with pytest.raises(ValueError, match="nonempty BGR uint8"):
        adapter.preprocess([np.zeros((0, 8, 3), dtype=np.uint8)])


def test_loads_vit_ema_from_ordinary_model_keys(adapter, tmp_path, monkeypatch):
    model = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False))
    monkeypatch.setitem(
        adapter._load_model.__globals__,
        "import_module",
        lambda _name: SimpleNamespace(build_detector=lambda _cfg: model),
    )
    checkpoint = tmp_path / "vit.pth"
    torch.save(
        {
            "state_dict": {
                "0.weight": torch.tensor([[2.0]]),
                "ema_0_weight": torch.tensor([[7.0]]),
            }
        },
        checkpoint,
    )
    assets = adapter.Assets("codino-vit-l", tmp_path, checkpoint)

    detector = adapter._load_model(assets, SimpleNamespace(model={}))

    assert detector(torch.tensor([[4.0]])).item() == 8.0


@pytest.mark.parametrize("change", ["failed", "wrong-engine", "wrong-batch"])
def test_trt16_measurements_reject_wrong_or_failed_parity_receipt(
    adapter, change, tmp_path
):
    assets = adapter.Assets("codino-vit-l", tmp_path, tmp_path / "checkpoint.pth")
    (tmp_path / adapter.PLAN_FILE).write_bytes(b"plan")
    receipt = adapter._parity_identity(assets, tmp_path, 1)
    receipt["status"] = "passed"
    if change == "failed":
        receipt["status"] = "failed"
    elif change == "wrong-engine":
        receipt["engine_sha256"] = "0" * 64
    else:
        receipt["batch_size"] = 2
    path = tmp_path / "parity.json"
    path.write_text(json.dumps(receipt))
    args = SimpleNamespace(
        backend=adapter.Backend.TRT16, engine_dir=tmp_path, parity=path
    )

    with pytest.raises(ValueError, match="parity"):
        adapter._require_parity(args, assets, 1)


def test_accuracy_parser_rejects_pt32(adapter):
    args = [
        "--model-id",
        "codino-swin-l",
        "--upstream",
        ".",
        "--weights",
        "weights.pth",
        "accuracy",
        "--device",
        "cuda:0",
        "--backend",
        "pt32",
        "--benchmark",
        ".",
        "--source",
        ".",
        "--output",
        "result",
    ]
    with pytest.raises(SystemExit) as failure:
        adapter._parser().parse_args(args)
    assert failure.value.code == 2

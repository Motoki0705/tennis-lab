"""Test the Co-DINO comparison contract with CPU-only synthetic inputs."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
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
        backend=adapter.Backend.TRT16,
        engine_dir=tmp_path,
        parity=path,
        parity_failed_diagnostic=False,
    )

    with pytest.raises(ValueError, match="parity"):
        adapter._require_parity(args, assets, 1)


@pytest.mark.parametrize(
    ("changed", "allowed"),
    [
        ("none", True),
        ("different_plan", False),
        ("missing_comparison", False),
        ("invalid_rows", False),
        ("passed", False),
        ("pt16", False),
    ],
)
def test_failed_parity_diagnostic_binds_receipt_to_trt16_plan(
    adapter, tmp_path, changed, allowed
):
    assets = adapter.Assets("codino-swin-l", tmp_path, tmp_path / "checkpoint.pth")
    (tmp_path / adapter.PLAN_FILE).write_bytes(b"plan")
    receipt = adapter._parity_identity(assets, tmp_path, 1)
    receipt.update(
        status="failed",
        pt16_vs_trt16={"passed": False, "metrics": {"checked_ids": 4, "iou_p05": 0.8}},
        reordered_trt16={"passed": True, "metrics": {"checked_ids": 4, "iou_p05": 1.0}},
        sha256="0" * 64,
    )
    if changed == "different_plan":
        receipt["engine_sha256"] = "0" * 64
    if changed == "missing_comparison":
        del receipt["pt16_vs_trt16"]
    if changed == "invalid_rows":
        receipt["pt16_vs_trt16"]["metrics"]["invalid"] = True
    if changed == "passed":
        receipt["status"] = "passed"
    raw = json.dumps(receipt).encode()
    path = tmp_path / "parity.json"
    path.write_bytes(raw)
    args = SimpleNamespace(
        backend=adapter.Backend.PT16 if changed == "pt16" else adapter.Backend.TRT16,
        engine_dir=tmp_path,
        parity=path,
        parity_failed_diagnostic=True,
    )
    if allowed:
        actual = adapter._require_parity(args, assets, 1)
        assert actual["status"] == "failed"
        assert actual["measurement_status"] == "parity_failed_diagnostic"
        assert actual["sha256"] == sha256(raw).hexdigest()
        assert actual["reference_backend"] == "PT16"
    else:
        with pytest.raises(ValueError, match="parity"):
            adapter._require_parity(args, assets, 1)


def test_diagnostic_accuracy_records_failed_parity_and_nvml_peak(
    adapter, tmp_path, monkeypatch
):
    from src.tennis_scene.evaluation.player_pose.scoring import FrameKey, Predictions

    monkeypatch.syspath_prepend(str(RUN.parent / "run-meiji-player-model-comparison"))
    parity = {
        "status": "failed",
        "measurement_status": "parity_failed_diagnostic",
        "sha256": "a" * 64,
        "reference_backend": "PT16",
    }
    cohort = {
        "benchmark_id": "fixed-cohort",
        "clips": [
            {
                "clip_id": "video/clip",
                "evaluation_frames": [4, 8],
                "source_videos": [{"camera_id": "cam0"}],
            }
        ],
    }
    frames = [FrameKey("video/clip", "cam0", frame) for frame in (4, 8)]
    prediction = Predictions(np.array([[0, 0, 2, 1]]), np.array([0.6]))

    @contextmanager
    def nvml(_device):
        samples = iter([100, 200, 260, 240])
        yield lambda: next(samples)

    @contextmanager
    def reader(_path):
        yield SimpleNamespace(read=lambda _frame: np.zeros((2, 3, 3), dtype=np.uint8))

    for name, value in {
        "_require_parity": lambda *_args: parity,
        "_cohort": lambda *_args: cohort,
        "load_reference_frames": lambda *_args, **_kwargs: frames,
        "load_detector": lambda *_args: lambda _images: [prediction],
        "pinned_file": lambda *_args: tmp_path / "video.mp4",
        "score_players": lambda _reference, rows: {"images": len(rows)},
        "_runtime": lambda _device: {},
        "_nvml_memory": nvml,
        "RandomAccessVideoReader": reader,
        "NATIVE_HW": (2, 3),
    }.items():
        monkeypatch.setitem(adapter._accuracy.__globals__, name, value)
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="fixture"))
    args = SimpleNamespace(
        backend=adapter.Backend.TRT16,
        engine_dir=tmp_path,
        parity_failed_diagnostic=True,
        source=tmp_path,
        benchmark=tmp_path,
        output=tmp_path / "diagnostic",
    )
    assets = adapter.Assets("codino-swin-l", tmp_path, tmp_path / "weights.pth")
    adapter._accuracy(args, assets, torch.device("cuda:0"))

    report = json.loads((args.output / "accuracy.json").read_bytes())
    assert report["measurement_status"] == "parity_failed_diagnostic"
    assert report["parity_status"] == "failed"
    assert report["trt16_vs_pt16_probe"] == parity
    assert report["nvml_used_bytes"] == {
        "before_load": 100,
        "after_load": 200,
        "peak_sampled": 260,
        "peak_delta": 160,
        "samples": 4,
    }
    assert report["score"] == {"images": 2}
    assert (
        report["predictions_sha256"]
        == sha256((args.output / "predictions.jsonl").read_bytes()).hexdigest()
    )


def test_diagnostic_speed_keeps_probe_with_timing_settings(
    adapter, tmp_path, monkeypatch
):
    from dataclasses import asdict

    parity = {
        "status": "failed",
        "measurement_status": "parity_failed_diagnostic",
        "sha256": "c" * 64,
        "reference_backend": "PT16",
    }
    schedule = SimpleNamespace(timed_ids_sha256="d" * 64, protocol=object())

    def benchmark(case, _batches, _adapters, *, protocol, **_kwargs):
        assert protocol is schedule.protocol
        return SimpleNamespace(failure=None, to_dict=lambda: {"case": asdict(case)})

    for name, value in {
        "_require_parity": lambda *_args: parity,
        "_batches": lambda *_args: ([], schedule),
        "benchmark": benchmark,
    }.items():
        monkeypatch.setitem(adapter._speed.__globals__, name, value)
    args = SimpleNamespace(
        backend=adapter.Backend.TRT16,
        engine_dir=tmp_path,
        parity_failed_diagnostic=True,
        batch_size=1,
        inputs=tmp_path,
        inputs_sha256=adapter.SPEED_SHA256,
        conversion=[],
        parity_not_evaluated_reason=adapter.PT32_NOT_MEASURED,
        output=tmp_path / "diagnostic",
    )
    assets = adapter.Assets("codino-swin-l", tmp_path, tmp_path / "weights.pth")
    adapter._speed(args, assets, torch.device("cuda:0"))

    report = json.loads((args.output / "speed-b1.json").read_bytes())
    assert report["measurement_status"] == "parity_failed_diagnostic"
    assert report["case"]["settings"]["trt16_vs_pt16_probe"] == parity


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


@pytest.fixture
def precision_probe(adapter, tmp_path, monkeypatch):
    batches = [
        adapter.Batch((f"frame-{i}",), (np.full((1, 1, 3), i, dtype=np.uint8),))
        for i in range(96)
    ]
    globals_ = adapter._precision_parity.__globals__

    def inputs(_directory, digest, size):
        assert digest == adapter.SPEED_SHA256
        assert size == 1
        return batches, None

    @contextmanager
    def nvml(_device):
        yield lambda: 2 * adapter.GIB

    monkeypatch.setitem(globals_, "_batches", inputs)
    monkeypatch.setitem(globals_, "_runtime", lambda _device: {})
    monkeypatch.setitem(globals_, "_nvml_memory", nvml)
    for name in ("empty_cache", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda *_args: None)
    for name in ("max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda _device: 100)
    return SimpleNamespace(
        args=SimpleNamespace(
            inputs=tmp_path,
            inputs_sha256=adapter.SPEED_SHA256,
            output=tmp_path / "precision.json",
        ),
        assets=adapter.Assets("codino-vit-l", tmp_path, tmp_path / "checkpoint.pth"),
        device=torch.device("cuda:0"),
        globals_=globals_,
    )


def test_cuda_precision_probe_compares_fixed_order_and_common_score(
    adapter, precision_probe, monkeypatch
):
    calls = []

    def load_detector(_assets, backend, device, engine_dir):
        assert device.type == "cuda" and engine_dir is None

        def detect(images):
            (image,) = images
            index = int(image[0, 0, 0])
            calls.append((backend, index))
            boxes, scores = [[index, 1, index + 20, 6]], [0.50]
            if backend is adapter.Backend.PT16:
                boxes.append([index, 10, index + 20, 16])
                scores.append(0.49)
            return [adapter.Predictions(np.array(boxes, dtype=float), np.array(scores))]

        return detect

    probe = precision_probe
    monkeypatch.setitem(probe.globals_, "load_detector", load_detector)
    adapter._precision_parity(probe.args, probe.assets, probe.device)

    receipt = json.loads(probe.args.output.read_text())
    assert calls == [
        (backend, i)
        for backend in (adapter.Backend.PT32, adapter.Backend.PT16)
        for i in range(96)
    ]
    assert receipt["ids"] == [f"frame-{i}" for i in range(96)]
    assert receipt["status"] == "measured"
    all_rows = receipt["comparisons"]["all_person_rows"]
    common = receipt["comparisons"]["common_score_rows"]
    assert all_rows["metrics"]["extra"] == 96 and not all_rows["passed"]
    assert common["metrics"]["iou_p05"] == 1 and common["passed"]
    assert common["metrics"]["matched_boxes"] == 96


def test_cuda_precision_probe_records_oom_without_fallback(
    adapter, precision_probe, monkeypatch
):
    def load_detector(_assets, backend, _device, _engine_dir):
        assert backend is adapter.Backend.PT32

        def detect(images):
            if images[0][0, 0, 0] == 1:
                raise torch.OutOfMemoryError("allocator limit")
            return [adapter.Predictions(np.empty((0, 4)), np.empty(0))]

        return detect

    probe = precision_probe
    monkeypatch.setitem(probe.globals_, "load_detector", load_detector)
    with pytest.raises(SystemExit, match="could not complete"):
        adapter._precision_parity(probe.args, probe.assets, probe.device)

    receipt = json.loads(probe.args.output.read_text())
    assert receipt["status"] == "failed" and "comparisons" not in receipt
    assert receipt["failure"]["status"] == "oom"
    assert receipt["failure"]["phase"] == "PT32"
    assert set(receipt["runs"]) == {"PT32"}
    assert receipt["runs"]["PT32"]["completed_images"] == 1


def test_verbose_build_options_are_scoped_to_diagnostic_builder(adapter, monkeypatch):
    from src.utils.models import tensorrt_build

    config = SimpleNamespace(builder_optimization_level=3, workspace=1024)
    builder = SimpleNamespace(
        create_builder_config=lambda: config, create_network=object()
    )
    logger = SimpleNamespace(min_severity="warning")

    def create_builder(log):
        assert log is logger
        assert log.min_severity == "verbose"
        return builder

    trt = SimpleNamespace(
        Logger=SimpleNamespace(VERBOSE="verbose"), Builder=create_builder
    )
    monkeypatch.setattr(tensorrt_build, "tensorrt_module", lambda: trt)

    with adapter._verbose_trt_builder(0):
        configured = tensorrt_build.tensorrt_module().Builder(logger)
        assert configured.create_network is builder.create_network
        assert configured.create_builder_config().builder_optimization_level == 0
        assert config.workspace == 1024
    assert tensorrt_build.tensorrt_module() is trt


def test_query_head_build_requires_explicit_diagnostic_mode(
    adapter, tmp_path, monkeypatch
):
    assets = adapter.Assets("codino-swin-l", tmp_path, tmp_path / "weights.pth")
    model = adapter.ExportManifest(
        model="codino-swin-l-query-head",
        settings=adapter._query_head_settings(assets, 1),
        sources={"full_export": "a" * 64},
        onnx_files={adapter.ONNX_FILE: "b" * 64},
        inputs=adapter.SWIN_QUERY_HEAD_INPUTS,
        outputs={"pred_boxes": adapter.TensorSpec(dtype="float32", shape=(1, 900, 4))},
    )
    (tmp_path / adapter.EXPORT_MANIFEST).write_text(model.model_dump_json())
    args = SimpleNamespace(
        engine_dir=tmp_path,
        batch_size=1,
        workspace_gib=1.0,
        diagnostic_query_head=False,
        diagnostic_optimization_level=3,
    )
    device = torch.device("cuda:0")
    monkeypatch.setitem(
        adapter._bundle.__globals__,
        "EngineBundle",
        SimpleNamespace(read=lambda _path: SimpleNamespace(export=model)),
    )
    with pytest.raises(ValueError, match="full Co-DINO detector"):
        adapter._bundle(assets, tmp_path)
    with pytest.raises(ValueError, match="pinned Co-DINO condition"):
        adapter._build(args, assets, device)

    args.diagnostic_query_head = True
    args.diagnostic_optimization_level = None
    with pytest.raises(ValueError, match="guarded Swin-L query-head export"):
        adapter._build(args, assets, device)

    @contextmanager
    def verbose(level):
        assert level == 3
        yield

    calls = []

    def build(directory, profiles, **options):
        assert directory == tmp_path
        assert options == {"device": device, "workspace_bytes": 1024**3}
        calls.append(tuple(spec.optimum for spec in profiles.values()))

    globals_ = adapter._build.__globals__
    monkeypatch.setitem(globals_, "_verbose_trt_builder", verbose)
    monkeypatch.setitem(globals_, "build_bundle", build)
    args.diagnostic_optimization_level = 3
    adapter._build(args, assets, device)
    assert calls == [
        (
            (1, 256, 288, 512),
            (1, 256, 144, 256),
            (1, 256, 72, 128),
            (1, 256, 36, 64),
            (1, 256, 18, 32),
        )
    ]


@pytest.mark.parametrize(
    ("workspace", "batch", "level", "query_head", "accepted"),
    [
        (4, 1, 3, False, True),
        (4, 1, None, False, False),
        (4, 1, 0, False, False),
        (4, 2, 3, False, False),
        (4, 1, 3, True, False),
        (5, 1, 3, False, False),
    ],
)
def test_four_gib_workspace_requires_full_batch_one_diagnostic_build(
    adapter, tmp_path, monkeypatch, workspace, batch, level, query_head, accepted
):
    assets = adapter.Assets("codino-vit-l", tmp_path, tmp_path / "weights.pth")
    model = adapter.ExportManifest(
        model=assets.model_id,
        settings=adapter._settings(batch),
        sources={"checkpoint": assets.weight_sha256},
        onnx_files={adapter.ONNX_FILE: "b" * 64},
        inputs={
            "pixels": adapter.TensorSpec(dtype="float32", shape=(batch, 3, 1152, 2048))
        },
        outputs={
            "pred_boxes": adapter.TensorSpec(dtype="float32", shape=(batch, 1500, 4))
        },
    )
    (tmp_path / adapter.EXPORT_MANIFEST).write_text(model.model_dump_json())
    args = SimpleNamespace(
        engine_dir=tmp_path,
        batch_size=batch,
        workspace_gib=workspace,
        diagnostic_query_head=query_head,
        diagnostic_optimization_level=level,
    )

    @contextmanager
    def verbose(optimization_level):
        assert optimization_level == 3
        yield

    calls = []

    def build(directory, profiles, *, device, workspace_bytes):
        calls.append((directory, profiles["pixels"].optimum, device, workspace_bytes))

    globals_ = adapter._build.__globals__
    monkeypatch.setitem(globals_, "_verbose_trt_builder", verbose)
    monkeypatch.setitem(globals_, "build_bundle", build)
    device = torch.device("cuda:0")
    if accepted:
        adapter._build(args, assets, device)
        assert calls == [(tmp_path, (1, 3, 1152, 2048), device, 4 * 1024**3)]
    else:
        with pytest.raises(ValueError, match="4 GiB for the guarded full detector"):
            adapter._build(args, assets, device)
        assert not calls


@pytest.mark.parametrize("failure", ["", "build", "parity"])
def test_four_gib_qualification_runs_parity_only_for_a_built_plan(tmp_path, failure):
    entrypoint = tmp_path / "codino_trt16_qualify.sh"
    entrypoint.write_bytes((RUN / entrypoint.name).read_bytes())
    (tmp_path / "codino_run.sh").write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\\t%s\\n' "$1" "$2" >> "$ATTEMPTS"
if [[ $1 == codino-swin-l && $2 == "$FAILURE" ]]; then
    printf 'Exceeded mem budget of 123. Need 456\\n'
    exit 7
fi
"""
    )
    out = tmp_path / "out"
    inputs = tmp_path / "timing inputs"
    repro = tmp_path / "repro"
    repro.mkdir()
    attempts = tmp_path / "attempts.txt"
    swin = out / "codino-swin-l" / "trt-workspace-4gib"
    vit = out / "codino-vit-l" / "trt-workspace-4gib"
    for path in (swin, vit):
        (path / "engine-b1").mkdir(parents=True)

    result = subprocess.run(
        ["bash", str(entrypoint), str(out), str(inputs)],
        env={
            **os.environ,
            "TENNIS_RUN_ID": "test-job",
            "TENNIS_REPRO_DIR": str(repro),
            "ATTEMPTS": str(attempts),
            "FAILURE": failure,
        },
        capture_output=True,
        text=True,
        check=False,
    )

    expected = ["codino-swin-l\tbuild", "codino-vit-l\tbuild", "codino-vit-l\tparity"]
    if failure != "build":
        expected.insert(1, "codino-swin-l\tparity")
    assert attempts.read_text().splitlines() == expected
    assert result.returncode == bool(failure)
    assert (repro / "output_dir.txt").read_text().strip() == str(out)
    if failure == "build":
        assert (
            "Exceeded mem budget of 123. Need 456"
            in (swin / "build-b1.log").read_text()
        )
        assert "Exceeded mem budget of 123. Need 456" in result.stdout


@pytest.mark.parametrize("breach", [None, "memory", "time"])
def test_trt_build_publishes_only_with_resource_headroom(
    adapter, tmp_path, monkeypatch, breach
):
    engine = tmp_path / "engine"
    engine.mkdir()
    graph_names = (
        adapter.EXPORT_MANIFEST,
        adapter.ONNX_FILE,
        f"{adapter.ONNX_FILE}.data",
    )
    for name in graph_names:
        (engine / name).write_bytes(b"qualified graph")
    args = SimpleNamespace(
        engine_dir=engine,
        batch_size=1,
        workspace_gib=1.0,
        diagnostic_query_head=breach == "time",
        diagnostic_optimization_level=0 if breach == "time" else None,
        receipt=tmp_path / "build.json",
    )
    assets = adapter.Assets("codino-vit-l", tmp_path, tmp_path / "checkpoint.pth")
    samples = iter(
        [
            adapter.GIB,
            adapter.DEVICE_MEMORY_LIMIT if breach == "memory" else 2 * adapter.GIB,
        ]
    )
    killed = []

    @contextmanager
    def nvml(_device):
        yield lambda: next(samples)

    class BuildProcess:
        returncode = None

        def __init__(self, command):
            if breach == "time":
                assert (
                    command[command.index("--diagnostic-optimization-level") + 1] == "0"
                )
            else:
                assert "--diagnostic-optimization-level" not in command
            assert ("--diagnostic-query-head" in command) == (breach == "time")
            stage = Path(command[command.index("--engine-dir") + 1])
            assert stage != engine
            for name in graph_names:
                assert (stage / name).samefile(engine / name)
            (stage / adapter.PLAN_FILE).write_bytes(b"candidate plan")
            (stage / adapter.ENGINE_MANIFEST).write_bytes(b"manifest")
            Path(command[command.index("--receipt") + 1]).write_text(
                json.dumps({"phase": "engine_build", "wall_ms": 1.0, "failure": None})
            )

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def wait(self, *, timeout):
            if breach:
                raise subprocess.TimeoutExpired("test build", timeout)
            self.returncode = 0
            return self.returncode

        def kill(self):
            killed.append(True)
            self.returncode = -9

    globals_ = adapter._build_with_resource_guard.__globals__
    monkeypatch.setitem(globals_, "_nvml_memory", nvml)
    monkeypatch.setitem(globals_, "available_ram_bytes", lambda: 16 * adapter.GIB)
    monkeypatch.setitem(globals_, "process_tree_rss_bytes", lambda: 4 * adapter.GIB)
    monkeypatch.setattr(subprocess, "Popen", BuildProcess)
    if breach == "time":
        clock = iter(
            (0, 1, adapter.DIAGNOSTIC_BUILD_SECONDS, adapter.DIAGNOSTIC_BUILD_SECONDS)
        )
        monkeypatch.setitem(globals_, "perf_counter", lambda: next(clock))

    if breach:
        reason = "14 GiB" if breach == "memory" else "14-minute limit"
        with pytest.raises(SystemExit, match=reason):
            adapter._build_with_resource_guard(args, assets, torch.device("cuda:0"))
        assert killed == [True]
        assert sorted(path.name for path in engine.iterdir()) == sorted(graph_names)
        args.output = tmp_path / "parity.json"
        args.inputs_sha256 = adapter.SPEED_SHA256
        with pytest.raises(SystemExit, match="No Co-DINO TensorRT engine"):
            adapter._parity(args, assets, torch.device("cuda:0"))
        assert json.loads(args.output.read_text())["status"] == "not_run"
    else:
        adapter._build_with_resource_guard(args, assets, torch.device("cuda:0"))
        assert (engine / adapter.PLAN_FILE).read_bytes() == b"candidate plan"
        assert (engine / adapter.ENGINE_MANIFEST).read_bytes() == b"manifest"
        assert not killed

    receipt = json.loads(args.receipt.read_text())
    assert receipt["resources"]["nvml_peak_sampled_bytes"] == (
        14 * adapter.GIB if breach == "memory" else 2 * adapter.GIB
    )
    assert (
        receipt["resources"]["host_ram"]["peak_process_tree_rss_bytes"]
        == 4 * adapter.GIB
    )
    assert (receipt["failure"] is not None) == (breach is not None)

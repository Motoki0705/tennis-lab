"""Official Co-DINO Swin-L and ViT-L on the fixed Meiji 4-camera inputs."""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Protocol, TypeAlias, TypeVar

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from src.tennis_scene.evaluation.player_pose.bundle import (
    load_manifest,
    load_reference_frames,
    pinned_file,
)
from src.tennis_scene.evaluation.player_pose.scoring import (
    FrameKey,
    Predictions,
    score_players,
)
from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark import (
    Backend,
    Batch,
    BenchmarkAdapter,
    BenchmarkCase,
    ConditionUnavailable,
    Conversion,
    ConversionResult,
    Failure,
    Stage,
    Status,
    benchmark,
    measure_conversion,
)
from src.utils.inference_benchmark_inputs import PinnedBenchmarkInputs, TimingSchedule
from src.utils.inference_parity import DetectionOutput, compare_detections
from src.utils.io import write_json_atomic
from src.utils.models.tensorrt_artifacts import (
    ENGINE_MANIFEST,
    EXPORT_MANIFEST,
    ONNX_FILE,
    PLAN_FILE,
    EngineBundle,
    ExportManifest,
    InputProfile,
    TensorSpec,
    require_digests,
)
from src.utils.models.tensorrt_build import build_bundle, export_bundle
from src.utils.models.tensorrt_runtime import TensorRTRunner
from src.utils.resource_guard import (
    HostRAMGuard,
    available_ram_bytes,
    process_tree_rss_bytes,
)
from src.utils.video.reader import RandomAccessVideoReader

UPSTREAM_COMMIT = "26653521e47157fdd819e764b4bb949057ea9f3b"
MMCV_COMMIT = "235c0253ab8806a2a2ee6954b4258a95358497ac"
COHORT_SHA256 = "3dc496513380a39d4511ff7f8711f4192eababa5109f6a0506f88a60baa70580"
SPEED_SHA256 = "64c74d75e5f1afe869911f1620b9c8e8a793fc4c4e4ac830f4abd97b21fb1a62"
TIMING_SHA256 = "39e362cb87c7c373f8c1ad25e5e28025aab89b1467be21ca3139c2fb456136a2"
TIMING_PATH = (
    Path(__file__).resolve().parents[1]
    / "run-person-model-speed-baseline/timing-protocol.json"
)
PT32_NOT_MEASURED = "PT32計測はスコープ外（ユーザー判断 2026-11-25）"
PARITY_FAILED_DIAGNOSTIC = "parity_failed_diagnostic"
IMAGE_SCALE = (2048, 1280)  # (long edge maximum, short edge maximum)
PAD_DIVISOR = 32
MEAN = (123.675, 116.28, 103.53)
STD = (58.395, 57.12, 57.375)
PERSON_LABEL = 0  # Contiguous COCO label for category ID 1.
NUM_CLASSES = 80
NMS_CONFIG = {"type": "soft_nms", "iou_threshold": 0.8}
NATIVE_HW = (1080, 1920)
ENGINE_CHW = (3, 1152, 2048)
INPUT_NAME = "pixels"
OUTPUT_NAMES = ("pred_logits", "pred_boxes")
SWIN_QUERY_HEAD_INPUTS = {
    f"/query/neck/{name}/gn/Add_output_0": TensorSpec(
        dtype="float16", shape=(1, 256, height, width)
    )
    for name, height, width in (
        ("convs.0", 288, 512),
        ("convs.1", 144, 256),
        ("convs.2", 72, 128),
        ("convs.3", 36, 64),
        ("extra_convs.0", 18, 32),
    )
}
ONNX_OPSET = 19
GIB = 1024**3
# Leave capacity for the CUDA context, libraries and WSL/display usage.
CUDA_ALLOCATOR_LIMIT = 12 * GIB
DEVICE_MEMORY_LIMIT = 14 * GIB
BUILD_SAMPLE_SECONDS = 0.5
DIAGNOSTIC_BUILD_SECONDS = 14 * 60
PARITY_PROBE_IMAGES = 4
PRECISION_IMAGES = 96
COMMON_SCORE = 0.50

ImageBGR: TypeAlias = NDArray[np.uint8]
RawOutput: TypeAlias = tuple[torch.Tensor, torch.Tensor]
Nms: TypeAlias = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float | str]],
    tuple[torch.Tensor, torch.Tensor],
]
Value = TypeVar("Value")


@dataclass(frozen=True)
class Release:
    config: str
    bytes: int
    sha256: str
    queries: int
    max_per_image: int


RELEASES = {
    "codino-swin-l": Release(
        "projects/configs/co_dino/co_dino_5scale_swin_large_16e_o365tococo.py",
        2_830_384_110,
        "bc36a67f964099d7e05ddc208dcec9c26dda87d3140382c513f184a34dde65a6",
        900,
        300,
    ),
    "codino-vit-l": Release(
        "projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco.py",
        2_934_763_233,
        "733d2ccde180a55151a68a6cab7c9f42b117d24d38d6197b37caf3189243256c",
        1500,
        1000,
    ),
}


@dataclass(frozen=True)
class Assets:
    model_id: str
    upstream: Path
    weights: Path

    @property
    def release(self) -> Release:
        return RELEASES[self.model_id]

    @property
    def config(self) -> Path:
        return self.upstream / self.release.config

    @property
    def weight_sha256(self) -> str:
        return self.release.sha256

    def verify(self) -> None:
        if self.model_id not in RELEASES:
            raise ValueError(f"Unknown Co-DINO release: {self.model_id}")
        git = ["git", "-C", str(self.upstream)]
        head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output([*git, "status", "--porcelain"], text=True)
        if head != UPSTREAM_COMMIT or changes:
            raise ValueError(f"Expected a clean Co-DETR checkout at {UPSTREAM_COMMIT}")
        if self.weights.stat().st_size != self.release.bytes or (
            dual_sha256(self.weights) != self.weight_sha256
        ):
            raise ValueError(
                f"Unexpected Co-DINO checkpoint size or SHA-256: {self.weights}"
            )


@dataclass(frozen=True)
class Geometry:
    original_hw: tuple[int, int]
    resized_hw: tuple[int, int]

    @property
    def scale_xyxy(self) -> tuple[float, float, float, float]:
        h, w = self.original_hw
        resized_h, resized_w = self.resized_hw
        return (resized_w / w, resized_h / h) * 2

    def metadata(self, batch_hw: tuple[int, int]) -> dict[str, object]:
        return {
            "ori_shape": (*self.original_hw, 3),
            "img_shape": (*self.resized_hw, 3),
            "batch_input_shape": batch_hw,
            "scale_factor": np.array(self.scale_xyxy, dtype=np.float32),
        }


def _geometry(image: ImageBGR) -> Geometry:
    if (
        image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or min(image.shape[:2]) < 1
    ):
        raise ValueError("Co-DINO expects a nonempty BGR uint8 image")
    h, w = image.shape[:2]
    factor = min(IMAGE_SCALE[0] / max(h, w), IMAGE_SCALE[1] / min(h, w))
    return Geometry((h, w), (int(h * factor + 0.5), int(w * factor + 0.5)))


def preprocess(images: Sequence[ImageBGR]) -> tuple[torch.Tensor, list[Geometry]]:
    """Official per-image resize/pad, then collate using the largest padded canvas."""
    geometries = [_geometry(image) for image in images]
    max_h = max(geometry.resized_hw[0] for geometry in geometries)
    max_w = max(geometry.resized_hw[1] for geometry in geometries)
    pad_h = (max_h + PAD_DIVISOR - 1) // PAD_DIVISOR * PAD_DIVISOR
    pad_w = (max_w + PAD_DIVISOR - 1) // PAD_DIVISOR * PAD_DIVISOR
    pixels = np.zeros((len(images), 3, pad_h, pad_w), np.float32)
    mean = np.array([MEAN], dtype=np.float64)
    inv_std = 1 / np.array([STD], dtype=np.float64)
    for i, (image, geometry) in enumerate(zip(images, geometries, strict=True)):
        h, w = geometry.resized_hw
        rgb = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR).astype(
            np.float32
        )
        cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB, rgb)
        cv2.subtract(rgb, mean, rgb)
        cv2.multiply(rgb, inv_std, rgb)
        pixels[i, :, :h, :w] = rgb.transpose(2, 0, 1)
    return torch.from_numpy(pixels), geometries


def _decode(
    output: RawOutput,
    geometries: Sequence[Geometry],
    release: Release,
    soft_nms: Nms,
) -> list[torch.Tensor]:
    logits, boxes = (tensor.float() for tensor in output)
    if logits.shape != (
        len(geometries),
        release.queries,
        NUM_CLASSES,
    ) or boxes.shape != (len(geometries), release.queries, 4):
        raise ValueError(
            "Co-DINO raw output does not align with the batch or query head"
        )
    if not (torch.isfinite(logits).all() & torch.isfinite(boxes).all()).item():
        raise ValueError("Non-finite Co-DINO query output")
    people = []
    for cls, bbox, geometry in zip(logits, boxes, geometries, strict=True):
        # CoDeformDETRHead._get_bboxes_single with the pinned CoDINOHead test_cfg.
        scores, indexes = cls.sigmoid().flatten().topk(release.queries)
        valid = scores > 0
        scores, indexes = scores[valid], indexes[valid]
        if not scores.numel():
            people.append(boxes.new_empty((0, 5)))
            continue
        labels = indexes % NUM_CLASSES
        center, extent = bbox[indexes // NUM_CLASSES].split(2, dim=-1)
        corners = torch.cat((center - extent * 0.5, center + extent * 0.5), dim=-1)
        h, w = geometry.resized_hw
        limit = torch.tensor((w, h, w, h), device=boxes.device, dtype=boxes.dtype)
        native = (corners.clamp(0, 1) * limit) / boxes.new_tensor(geometry.scale_xyxy)
        dets, kept = soft_nms(native, scores, labels, NMS_CONFIG)
        if not torch.isfinite(dets).all().item():
            raise ValueError("Non-finite Co-DINO Soft-NMS output")
        dets, labels = (
            dets[: release.max_per_image],
            labels[kept[: release.max_per_image]],
        )
        positive = (dets[:, 2:4] > dets[:, :2]).all(dim=1)
        people.append(dets[(labels == PERSON_LABEL) & positive])
    return people


class Stages(Protocol):
    def stage(self, stage: Stage, operation: Callable[[], Value]) -> Value: ...
    def measure_forward(
        self, backend: Backend, operation: Callable[[], Value]
    ) -> Value: ...


class _DirectStages:
    def stage(self, stage: Stage, operation: Callable[[], Value]) -> Value:
        return operation()

    def measure_forward(
        self, backend: Backend, operation: Callable[[], Value]
    ) -> Value:
        return operation()


_DIRECT = _DirectStages()


def _upstream(assets: Assets) -> tuple[Any, Nms]:
    mmcv = import_module("mmcv")
    detection = import_module("mmdet")
    if not Path(detection.__file__).resolve().is_relative_to(assets.upstream.resolve()):
        raise RuntimeError("Set PYTHONPATH to the pinned Sense-X/Co-DETR checkout")
    if mmcv.__version__ != "1.5.0" or detection.__version__ != "2.25.3":
        raise RuntimeError(
            "Co-DINO requires the pinned MMDetection 2.25.3 and MMCV 1.5.0"
        )
    extension = import_module("mmcv._ext")
    if extension.CODINO_MMCV_COMMIT != MMCV_COMMIT:
        raise RuntimeError("Run the Co-DINO MMCV setup before loading a detector")
    config = mmcv.Config.fromfile(str(assets.config))
    test = config.data.test.pipeline[1]
    transforms = test["transforms"]
    query = config.model.query_head
    head = config.model.test_cfg[0]
    if (
        test["type"] != "MultiScaleFlipAug"
        or tuple(test["img_scale"]) != IMAGE_SCALE
        or test["flip"]
        or transforms[0] != {"type": "Resize", "keep_ratio": True}
        or transforms[2]
        != {"type": "Normalize", "mean": list(MEAN), "std": list(STD), "to_rgb": True}
        or transforms[3] != {"type": "Pad", "size_divisor": PAD_DIVISOR}
        or config.model.get("eval_module", "detr") != "detr"
        or not config.model.get("with_attn_mask", True)
        or config.model.get("mask_head") is not None
        or query.num_query != assets.release.queries
        or query.num_classes != NUM_CLASSES
        or not query.loss_cls.use_sigmoid
        or head != {"max_per_img": assets.release.max_per_image, "nms": NMS_CONFIG}
    ):
        raise ValueError("Official Co-DINO input, query or Soft-NMS config differs")
    categories = import_module("mmdet.datasets.coco").CocoDataset.CLASSES
    if len(categories) != NUM_CLASSES or categories[PERSON_LABEL] != "person":
        raise ValueError("Unexpected Co-DINO COCO category mapping")
    return config, import_module("mmcv.ops").batched_nms


def _load_model(assets: Assets, config: Any) -> nn.Module:
    import_module("projects.models")
    models = import_module("mmdet.models")
    model = models.build_detector(config.model)
    checkpoint = torch.load(
        assets.weights, map_location="cpu", weights_only=True, mmap=True
    )
    weights = checkpoint["state_dict"]
    if assets.model_id == "codino-vit-l":
        # The release saves EMA inference values at the regular model keys.
        # The training hook stores the unsmoothed backup under ema_* names.
        inference = {
            name: value
            for name, value in weights.items()
            if not name.startswith("ema_")
        }
        backup_keys = weights.keys() - inference.keys()
        if backup_keys != {f"ema_{name.replace('.', '_')}" for name in inference}:
            raise ValueError("Unexpected Co-DINO ViT-L EMA backup keys")
        weights = inference
    model.load_state_dict(weights, strict=True)
    return model.eval()


class QueryModel(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixels: torch.Tensor, geometry: Sequence[Geometry]) -> RawOutput:
        batch_hw = (pixels.shape[-2], pixels.shape[-1])
        metas = [item.metadata(batch_hw) for item in geometry]
        feats = self.model.extract_feat(pixels, metas)
        logits, boxes, *_ = self.model.query_head(feats, metas)
        return logits[-1], boxes[-1]


@dataclass
class Detector:
    backend: Backend
    device: torch.device
    model: Callable[[torch.Tensor, Sequence[Geometry]], RawOutput]
    release: Release
    soft_nms: Nms

    @torch.inference_mode()
    def __call__(
        self, images: Sequence[ImageBGR], stages: Stages = _DIRECT
    ) -> list[Predictions]:
        if not len(images):
            return []
        pixels, geometry = stages.stage(Stage.PREPROCESS, lambda: preprocess(images))
        payload = stages.stage(Stage.H2D, lambda: pixels.to(self.device))

        def forward() -> RawOutput:
            with torch.autocast(
                self.device.type,
                dtype=torch.float16,
                enabled=self.backend is Backend.PT16,
            ):
                return self.model(payload, geometry)

        output = stages.measure_forward(self.backend, forward)
        people = stages.stage(
            Stage.POSTPROCESS,
            lambda: _decode(output, geometry, self.release, self.soft_nms),
        )
        cpu_rows = stages.stage(
            Stage.D2H, lambda: [row.cpu().numpy() for row in people]
        )
        return stages.stage(
            Stage.POSTPROCESS,
            lambda: [Predictions(row[:, :4], row[:, 4]) for row in cpu_rows],
        )


def _settings(batch: int) -> dict[str, Any]:
    return {
        "upstream_commit": UPSTREAM_COMMIT,
        "mmcv_commit": MMCV_COMMIT,
        "opset": ONNX_OPSET,
        "native_hw": list(NATIVE_HW),
        "input_shape": [batch, *ENGINE_CHW],
        "msda": "official MMCV Torch GridSample FP32",
        "io_dtype": "float32",
    }


def _bundle(assets: Assets, directory: Path) -> tuple[EngineBundle, int]:
    bundle = EngineBundle.read(directory)
    if bundle.export.model != assets.model_id:
        raise ValueError("A full Co-DINO detector engine is required for evaluation")
    batch = bundle.export.settings["input_shape"][0]
    if type(batch) is not int or batch not in (1, 2):
        raise ValueError("Co-DINO TensorRT requires a fixed B=1 or B=2 export")
    return bundle.for_model(
        model=assets.model_id,
        settings=_settings(batch),
        sources={"checkpoint": assets.weight_sha256},
        inputs={INPUT_NAME: TensorSpec(dtype="float32", shape=(batch, *ENGINE_CHW))},
        outputs={
            "pred_logits": TensorSpec(
                dtype="float32", shape=(batch, assets.release.queries, NUM_CLASSES)
            ),
            "pred_boxes": TensorSpec(
                dtype="float32", shape=(batch, assets.release.queries, 4)
            ),
        },
    ), batch


def load_detector(
    assets: Assets, backend: Backend, device: torch.device, engine_dir: Path | None
) -> Detector:
    """Load an explicit backend after Assets.verify(). Each call preserves image order."""
    if backend not in (Backend.PT32, Backend.PT16, Backend.TRT16):
        raise ValueError(f"Unsupported Co-DINO backend: {backend}")
    if device.type != "cuda" and backend is not Backend.PT32:
        raise ValueError(f"Co-DINO {backend} requires CUDA")
    if (backend is Backend.TRT16) != (engine_dir is not None):
        raise ValueError("--engine-dir is required for TRT16 and only applies to TRT16")
    config, nms = _upstream(assets)
    model: Callable[[torch.Tensor, Sequence[Geometry]], RawOutput]
    if backend is Backend.TRT16:
        assert engine_dir is not None
        bundle, batch = _bundle(assets, engine_dir)
        runner = TensorRTRunner(bundle, device)

        def trt(pixels: torch.Tensor, geometry: Sequence[Geometry]) -> RawOutput:
            if len(geometry) != batch or any(
                item.original_hw != NATIVE_HW for item in geometry
            ):
                raise ValueError(
                    f"Co-DINO TensorRT requires B={batch} and native {NATIVE_HW}"
                )
            result = runner({INPUT_NAME: pixels})
            return result[OUTPUT_NAMES[0]], result[OUTPUT_NAMES[1]]

        model = trt
    else:
        model = QueryModel(_load_model(assets, config)).to(device)
    return Detector(backend, device, model, assets.release, nms)


def benchmark_adapter(
    assets: Assets, backend: Backend, device: torch.device, engine_dir: Path | None
) -> BenchmarkAdapter[Sequence[ImageBGR], list[Predictions]]:
    engines = {"model": engine_dir / PLAN_FILE} if engine_dir is not None else {}
    return BenchmarkAdapter(
        backend,
        lambda: load_detector(assets, backend, device, engine_dir),
        {"model": assets.weights},
        engines,
    )


class _TraceModel(nn.Module):
    def __init__(self, query: QueryModel, batch: int) -> None:
        super().__init__()
        self.query = query
        self.geometry = [Geometry(NATIVE_HW, ENGINE_CHW[-2:])] * batch

    def forward(self, pixels: torch.Tensor) -> RawOutput:
        logits, boxes = self.query(pixels, self.geometry)
        return logits.contiguous(), boxes.contiguous()


def _export(assets: Assets, directory: Path, batch: int) -> None:
    onnx = import_module("onnx")
    fp16 = import_module("onnxruntime.transformers.float16")
    sort_graph = import_module(
        "onnxruntime.transformers.onnx_model"
    ).OnnxModel.graph_topological_sort

    def write_onnx(path: Path) -> None:
        config, _ = _upstream(assets)
        if assets.model_id == "codino-swin-l":
            # Checkpointing recomputes activations only during training. Its
            # autograd wrapper is unnecessary in the inference trace.
            config.model.backbone.use_checkpoint = False
        traced = _TraceModel(QueryModel(_load_model(assets, config)), batch).eval()
        with TemporaryDirectory(dir=path.parent) as temporary:
            fp32 = Path(temporary) / "fp32.onnx"
            mha_fastpath = torch.backends.mha.get_fastpath_enabled()
            try:
                torch.backends.mha.set_fastpath_enabled(False)
                with torch.no_grad():
                    torch.onnx.export(
                        traced,
                        (torch.zeros(batch, *ENGINE_CHW),),
                        str(fp32),
                        input_names=[INPUT_NAME],
                        output_names=list(OUTPUT_NAMES),
                        dynamo=False,
                        opset_version=ONNX_OPSET,
                    )
            finally:
                torch.backends.mha.set_fastpath_enabled(mha_fastpath)
            del traced
            graph = onnx.load(fp32)
            domains = {node.domain for node in graph.graph.node}
            if domains - {""} or not any(
                node.op_type == "GridSample" for node in graph.graph.node
            ):
                raise ValueError(f"Unexpected Co-DINO ONNX operator domains: {domains}")
            typed = fp16.convert_float_to_float16(
                graph,
                keep_io_types=True,
                op_block_list=[
                    *fp16.DEFAULT_OP_BLOCK_LIST,
                    "GridSample",
                    "Softmax",
                    "LayerNormalization",
                ],
            )
            sort_graph(typed.graph)
            onnx.save_model(
                typed, path, save_as_external_data=True, location=f"{path.name}.data"
            )

    export_bundle(
        directory,
        model=assets.model_id,
        settings=_settings(batch),
        sources={"checkpoint": assets.weights},
        export=write_onnx,
    )


def _require_full_export(export: ExportManifest, assets: Assets, batch: int) -> None:
    if (
        export.model != assets.model_id
        or export.sources != {"checkpoint": assets.weight_sha256}
        or export.settings != _settings(batch)
    ):
        raise ValueError("TensorRT export does not match the pinned Co-DINO condition")


def _query_head_settings(assets: Assets, batch: int) -> dict[str, Any]:
    if assets.model_id != "codino-swin-l" or batch != 1:
        raise ValueError("The query-head diagnostic requires Swin-L B=1")
    return {
        "diagnostic_partition": "query_head",
        "checkpoint_sha256": assets.weight_sha256,
        "source_detector_settings": _settings(batch),
    }


def _export_query_head(
    assets: Assets, directory: Path, source: Path, batch: int
) -> None:
    settings = _query_head_settings(assets, batch)
    manifest_path = source / EXPORT_MANIFEST
    full = ExportManifest.model_validate_json(manifest_path.read_bytes())
    _require_full_export(full, assets, batch)
    require_digests(source, full.onnx_files, dual_sha256)
    onnx = import_module("onnx")

    def write_onnx(path: Path) -> None:
        graph = onnx.load(source / ONNX_FILE, load_external_data=False)
        graph = onnx.shape_inference.infer_shapes(graph, data_prop=True)
        head = onnx.utils.Extractor(graph).extract_model(
            list(SWIN_QUERY_HEAD_INPUTS), list(OUTPUT_NAMES)
        )
        if any(
            node.name.startswith(("/query/backbone/", "/query/neck/"))
            and node.op_type != "Constant"
            for node in head.graph.node
        ):
            raise ValueError(
                "The extracted query head still computes backbone or neck features"
            )
        # Keep initializer offsets and tensor types from the verified full export.
        data = f"{ONNX_FILE}.data"
        shutil.copyfile(source / data, path.with_name(data))
        path.write_bytes(head.SerializeToString())

    export_bundle(
        directory,
        model=f"{assets.model_id}-query-head",
        settings=settings,
        sources={"full_export": manifest_path},
        export=write_onnx,
    )


class _BuilderOverrides:
    def __init__(self, native: Any, **methods: Callable[..., Any]) -> None:
        self._native = native
        self.__dict__.update(methods)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._native, name)


@contextmanager
def _verbose_trt_builder(level: int) -> Iterator[None]:
    """Configure the guarded child while reusing the shared typed plan checks."""
    from unittest.mock import patch

    build_api = import_module("src.utils.models.tensorrt_build")
    trt = build_api.tensorrt_module()

    def builder(logger: Any) -> _BuilderOverrides:
        logger.min_severity = trt.Logger.VERBOSE
        native = trt.Builder(logger)

        def config() -> Any:
            settings = native.create_builder_config()
            settings.builder_optimization_level = level
            return settings

        return _BuilderOverrides(native, create_builder_config=config)

    with patch.object(
        build_api,
        "tensorrt_module",
        return_value=_BuilderOverrides(trt, Builder=builder),
    ):
        yield


def _build(args: argparse.Namespace, assets: Assets, device: torch.device) -> None:
    export = ExportManifest.model_validate_json(
        (args.engine_dir / EXPORT_MANIFEST).read_bytes()
    )
    workspace = args.workspace_gib
    level = args.diagnostic_optimization_level
    if not (
        0 < workspace <= 2
        or (
            workspace == 4
            and level == 3
            and args.batch_size == 1
            and not args.diagnostic_query_head
        )
    ):
        raise ValueError(
            "Use up to 2 GiB of workspace, or 4 GiB for the guarded full detector "
            "at batch 1 with --diagnostic-optimization-level 3"
        )
    if args.diagnostic_query_head:
        settings = _query_head_settings(assets, args.batch_size)
        if (
            level is None
            or export.model != f"{assets.model_id}-query-head"
            or export.sources.keys() != {"full_export"}
            or export.settings != settings
            or export.inputs != SWIN_QUERY_HEAD_INPUTS
        ):
            raise ValueError(
                "TensorRT build requires the guarded Swin-L query-head export"
            )
        shapes = {name: spec.shape for name, spec in SWIN_QUERY_HEAD_INPUTS.items()}
    else:
        _require_full_export(export, assets, args.batch_size)
        shapes = {INPUT_NAME: (args.batch_size, *ENGINE_CHW)}
    with nullcontext() if level is None else _verbose_trt_builder(level):
        build_bundle(
            args.engine_dir,
            {
                name: InputProfile(minimum=shape, optimum=shape, maximum=shape)
                for name, shape in shapes.items()
            },
            device=device,
            workspace_bytes=int(workspace * GIB),
        )


@contextmanager
def _nvml_memory(device: torch.device) -> Iterator[Callable[[], int]]:
    nvml = import_module("pynvml")
    try:
        nvml.nvmlInit()
        try:
            handle = nvml.nvmlDeviceGetHandleByUUID(
                str(torch.cuda.get_device_properties(device).uuid)
            )
            yield lambda: int(nvml.nvmlDeviceGetMemoryInfo(handle).used)
        finally:
            nvml.nvmlShutdown()
    except nvml.NVMLError as error:
        raise RuntimeError(f"Co-DINO NVML memory telemetry failed: {error}") from error


def _check_device_memory(used: int) -> None:
    if used >= DEVICE_MEMORY_LIMIT:
        raise ConditionUnavailable(
            Status.UNAVAILABLE,
            f"Co-DINO reached the 14 GiB device limit: {used} bytes used",
        )


def _build_with_resource_guard(
    args: argparse.Namespace, assets: Assets, device: torch.device
) -> None:
    _require_new(args.receipt)
    started = perf_counter()
    ram = HostRAMGuard()
    device_samples: list[int] = []
    process: subprocess.Popen[bytes] | None = None
    engine_sha256 = None
    level = args.diagnostic_optimization_level
    plan = args.engine_dir / PLAN_FILE
    manifest = args.engine_dir / ENGINE_MANIFEST

    def sample(used: Callable[[], int]) -> None:
        device_samples.append(used())
        elapsed = perf_counter() - started
        host_failure = ram.sample(
            available_ram_bytes(),
            elapsed,
            rss_bytes=process_tree_rss_bytes(),
        )
        _check_device_memory(device_samples[-1])
        if host_failure:
            raise ConditionUnavailable(Status.UNAVAILABLE, host_failure)
        if level is not None and elapsed >= DIAGNOSTIC_BUILD_SECONDS:
            raise ConditionUnavailable(
                Status.UNAVAILABLE,
                "Co-DINO diagnostic build reached its 14-minute limit",
            )

    try:
        _require_new(plan)
        _require_new(manifest)
        # TensorRT's own allocations are outside the Torch allocator budget.
        # Supervise a separate process, and publish its plan only after the guard passes.
        with TemporaryDirectory(prefix=".codino-build-", dir=args.engine_dir) as tmp:
            stage = Path(tmp)
            for name in (EXPORT_MANIFEST, ONNX_FILE, f"{ONNX_FILE}.data"):
                os.link(args.engine_dir / name, stage / name)
            worker_receipt = stage / "build.json"
            command = [
                sys.executable,
                "-B",
                "-u",
                str(Path(__file__).resolve()),
                "--model-id",
                assets.model_id,
                "--upstream",
                str(assets.upstream),
                "--weights",
                str(assets.weights),
                "build",
                "--build-worker",
                "--device",
                str(device),
                "--engine-dir",
                str(stage),
                "--batch-size",
                str(args.batch_size),
                "--workspace-gib",
                str(args.workspace_gib),
                "--receipt",
                str(worker_receipt),
            ]
            if level is not None:
                command.extend(["--diagnostic-optimization-level", str(level)])
            if args.diagnostic_query_head:
                command.append("--diagnostic-query-head")
            with _nvml_memory(device) as used:
                sample(used)
                with subprocess.Popen(command) as process:
                    try:
                        while True:
                            try:
                                exit_code = process.wait(timeout=BUILD_SAMPLE_SECONDS)
                                break
                            except subprocess.TimeoutExpired:
                                sample(used)
                        sample(used)
                    finally:
                        if process.returncode is None:
                            process.kill()
            if not worker_receipt.is_file():
                raise RuntimeError(
                    f"TensorRT build worker exited {exit_code} without a receipt"
                )
            result = _conversion(worker_receipt)
            if exit_code != 0 and result.failure is None:
                raise RuntimeError(f"TensorRT build worker exited {exit_code}")
            if result.failure is None:
                digest = dual_sha256(stage / PLAN_FILE)
                os.link(stage / PLAN_FILE, plan)
                try:
                    os.link(stage / ENGINE_MANIFEST, manifest)
                except OSError:
                    plan.unlink()
                    raise
                engine_sha256 = digest
    except (OSError, RuntimeError, ValueError) as error:
        status = (
            error.status
            if isinstance(error, ConditionUnavailable)
            else Status.CONVERSION_FAILED
        )
        result = ConversionResult(
            Conversion.ENGINE_BUILD,
            None,
            Failure(
                status, Conversion.ENGINE_BUILD, f"{type(error).__name__}: {error}"
            ),
        )
    peak = max(device_samples, default=None)
    write_json_atomic(
        args.receipt,
        {
            **asdict(result),
            **_condition(assets),
            "engine_sha256": engine_sha256,
            "job_id": os.getenv("TENNIS_RUN_ID"),
            "batch_size": args.batch_size,
            "workspace_gib": args.workspace_gib,
            "diagnostic_partition": "query_head"
            if args.diagnostic_query_head
            else None,
            "diagnostic_optimization_level": level,
            "diagnostic_timeout_seconds": DIAGNOSTIC_BUILD_SECONDS
            if level is not None
            else None,
            "worker_exit_code": None if process is None else process.returncode,
            "elapsed_sec": perf_counter() - started,
            "resources": {
                "sample_interval_seconds": BUILD_SAMPLE_SECONDS,
                "nvml_device_limit_bytes": DEVICE_MEMORY_LIMIT,
                "nvml_peak_sampled_bytes": peak,
                "nvml_peak_sampled_delta_bytes": None
                if peak is None
                else peak - device_samples[0],
                "host_ram": ram.report(),
            },
        },
    )
    if result.failure is not None:
        raise SystemExit(result.failure.message)


def _condition(assets: Assets) -> dict[str, Any]:
    return {
        "model": assets.model_id,
        "weight_sha256": assets.weight_sha256,
        "config": assets.release.config,
        "upstream_commit": UPSTREAM_COMMIT,
        "mmcv_commit": MMCV_COMMIT,
        "tta": False,
        "score_cutoff": None,
        "queries": assets.release.queries,
        "max_per_img": assets.release.max_per_image,
    }


def _runtime(device: torch.device) -> dict[str, Any]:
    binary = Path(import_module("codino_mmcv_ops").__file__)
    return {
        "job_id": os.getenv("TENNIS_RUN_ID"),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": str(torch.__version__),
        "opencv": cv2.__version__,
        "cuda": torch.version.cuda,
        "mmcv": "1.5.0",
        "mmcv_ops_sha256": dual_sha256(binary),
        "mmcv_msda": "CUDA native FP32"
        if device.type == "cuda"
        else "CPU official PyTorch",
        "tf32": False,
        "host_threads": torch.get_num_threads(),
        "opencv_threads": cv2.getNumThreads(),
    }


def _cohort(args: argparse.Namespace) -> dict[str, Any]:
    if args.manifest_sha256 != COHORT_SHA256:
        raise ValueError("Use the published Meiji player evaluation manifest SHA-256")
    manifest = load_manifest(args.benchmark, expected_sha256=COHORT_SHA256)
    pinned_file(
        args.source,
        {
            "path": "manifest.json",
            "sha256": manifest["source_benchmark"]["manifest_sha256"],
        },
    )
    return manifest


def _parity_identity(assets: Assets, directory: Path, batch: int) -> dict[str, Any]:
    return {
        "model": assets.model_id,
        "batch_size": batch,
        "weight_sha256": assets.weight_sha256,
        "engine_sha256": dual_sha256(directory / PLAN_FILE),
        "upstream_commit": UPSTREAM_COMMIT,
        "inputs_sha256": SPEED_SHA256,
    }


def _require_parity(
    args: argparse.Namespace, assets: Assets, batch: int
) -> dict[str, Any] | None:
    if args.backend is Backend.PT16:
        if args.parity is not None or args.parity_failed_diagnostic:
            raise ValueError("--parity is a TRT16 vs PT16 receipt")
        return None
    if args.engine_dir is None or args.parity is None:
        raise ValueError(
            "TRT16 measurements require --engine-dir and an explicit --parity receipt"
        )
    raw = args.parity.read_bytes()
    receipt = json.loads(raw)
    if any(
        receipt.get(key) != value
        for key, value in _parity_identity(assets, args.engine_dir, batch).items()
    ):
        raise ValueError("TRT16 parity receipt belongs to a different condition")
    if args.parity_failed_diagnostic:
        comparisons = [
            receipt.get(kind) for kind in ("pt16_vs_trt16", "reordered_trt16")
        ]
        if (
            batch != 1
            or receipt.get("status") != "failed"
            or not all(
                isinstance(result, dict)
                and type(result.get("passed")) is bool
                and isinstance(metrics := result.get("metrics"), dict)
                and metrics.get("checked_ids") == PARITY_PROBE_IMAGES
                and not metrics.get("invalid")
                for result in comparisons
            )
            or all(result["passed"] for result in comparisons)
        ):
            raise ValueError(
                "The TRT16 diagnostic requires a completed failed B=1 parity probe"
            )
        receipt["measurement_status"] = PARITY_FAILED_DIAGNOSTIC
    elif receipt.get("status") != "passed":
        raise ValueError(
            "TRT16 conversion did not pass detection and image-order parity"
        )
    return {**receipt, "sha256": sha256(raw).hexdigest(), "reference_backend": "PT16"}


def _require_new(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Co-DINO output already exists: {path}")


def _accuracy(args: argparse.Namespace, assets: Assets, device: torch.device) -> None:
    from prediction_rows import PredictionHeader, write_predictions

    path = args.output / "predictions.jsonl"
    receipt = args.output / "accuracy.json"
    _require_new(path)
    _require_new(receipt)
    parity = _require_parity(args, assets, 1)
    manifest = _cohort(args)
    references = load_reference_frames(args.benchmark, expected_sha256=COHORT_SHA256)
    header = PredictionHeader(
        manifest["benchmark_id"],
        COHORT_SHA256,
        assets.model_id,
        args.backend.value.lower(),
        False,
    )
    predictions = {}
    samples = []
    with (
        _nvml_memory(device) if args.parity_failed_diagnostic else nullcontext(None)
    ) as used:
        if used is not None:
            samples.append(used())
            _check_device_memory(samples[-1])
        detector = load_detector(assets, args.backend, device, args.engine_dir)
        if used is not None:
            samples.append(used())
            _check_device_memory(samples[-1])
        for clip in manifest["clips"]:
            for video in clip["source_videos"]:
                camera = video["camera_id"]
                media = pinned_file(args.source, video)
                print(
                    f"{assets.model_id} {args.backend} {clip['clip_id']} {camera}",
                    flush=True,
                )
                with RandomAccessVideoReader(media) as reader:
                    for frame_id in clip["evaluation_frames"]:
                        frame = reader.read(frame_id)
                        if frame.shape != (*NATIVE_HW, 3):
                            raise ValueError(
                                f"Unexpected Meiji native size: {media}, frame {frame_id}"
                            )
                        (row,) = detector([frame])
                        if used is not None:
                            samples.append(used())
                            _check_device_memory(samples[-1])
                        predictions[FrameKey(clip["clip_id"], camera, frame_id)] = row
    write_predictions(path, header, predictions, expected_frames=references)
    runtime = {**_runtime(device), "batch_size": 1}
    if args.backend is Backend.TRT16:
        runtime.update(
            mmcv_msda="TensorRT ONNX GridSample",
            tensorrt=import_module("tensorrt").__version__,
        )
    diagnostic = {}
    if samples:
        diagnostic = {
            "measurement_status": PARITY_FAILED_DIAGNOSTIC,
            "nvml_used_bytes": {
                "before_load": samples[0],
                "after_load": samples[1],
                "peak_sampled": max(samples),
                "peak_delta": max(samples) - samples[0],
                "samples": len(samples),
            },
        }
    write_json_atomic(
        receipt,
        {
            **_condition(assets),
            **diagnostic,
            "condition": header.as_json(),
            "runtime": runtime,
            "predictions_sha256": dual_sha256(path),
            "parity_status": parity["status"] if parity else "not_evaluated",
            "parity_not_evaluated_reason": None
            if parity
            else args.parity_not_evaluated_reason,
            "trt16_vs_pt16_probe": parity,
            "score": score_players(references, predictions),
        },
    )


def _batches(
    directory: Path, digest: str, batch: int, *, limit: int | None = None
) -> tuple[list[Batch[Sequence[ImageBGR]]], TimingSchedule]:
    if digest != SPEED_SHA256:
        raise ValueError("Use the published Meiji person speed manifest SHA-256")
    inputs = PinnedBenchmarkInputs(
        directory, TIMING_PATH, manifest_sha256=digest, timing_sha256=TIMING_SHA256
    )
    schedule = inputs.schedule("frames", batch)
    rows = {row["id"]: row for row in inputs.rows("frames")}

    def image(key: str) -> ImageBGR:
        row = rows[key]
        pixels = np.load(inputs.verified_asset(row), allow_pickle=False)
        if pixels.dtype != np.uint8 or list(pixels.shape) != row["shape"]:
            raise ValueError(f"Wrong pinned speed frame dtype/size: {key}")
        return pixels

    batches: list[Batch[Sequence[ImageBGR]]] = [
        Batch(ids, tuple(image(key) for key in ids))
        for ids in schedule.batch_ids[:limit]
    ]
    if limit is None:
        schedule.require_batches([batch.ids for batch in batches])
    return batches, schedule


def _conversion(path: Path) -> ConversionResult:
    data = json.loads(path.read_bytes())
    failure = data["failure"]
    return ConversionResult(
        Conversion(data["phase"]),
        data["wall_ms"],
        Failure(Status(failure["status"]), failure["phase"], failure["message"])
        if failure
        else None,
    )


def _speed(args: argparse.Namespace, assets: Assets, device: torch.device) -> None:
    path = args.output / f"speed-b{args.batch_size}.json"
    _require_new(path)
    parity = _require_parity(args, assets, args.batch_size)
    batches, schedule = _batches(args.inputs, args.inputs_sha256, args.batch_size)
    case = BenchmarkCase(
        assets.model_id,
        args.backend,
        args.batch_size,
        "image",
        SPEED_SHA256,
        {
            **_condition(assets),
            "host_threads": torch.get_num_threads(),
            "opencv_threads": cv2.getNumThreads(),
            "timing_protocol_sha256": TIMING_SHA256,
            "timed_input_ids_sha256": schedule.timed_ids_sha256,
            "input_decode": "predecoded BGR",
            "input_hw": list(ENGINE_CHW[-2:]),
            "cuda_stream": "non-default",
            "trt16_vs_pt16_probe": parity,
        },
    )
    # Like #2487, the common timing report's reference is PT32. The independent,
    # limited TRT16 vs PT16 probe gates use and is linked in the settings.
    report = benchmark(
        case,
        batches,
        {
            args.backend: benchmark_adapter(
                assets, args.backend, device, args.engine_dir
            )
        },
        device=device,
        dedicated_stream=True,
        protocol=schedule.protocol,
        conversion=tuple(map(_conversion, args.conversion)),
        parity_not_evaluated_reason=args.parity_not_evaluated_reason,
    )
    payload = report.to_dict()
    if args.parity_failed_diagnostic:
        payload["measurement_status"] = PARITY_FAILED_DIAGNOSTIC
    write_json_atomic(path, payload)
    if report.failure is not None:
        raise SystemExit(report.failure.message)


def _parity(args: argparse.Namespace, assets: Assets, device: torch.device) -> None:
    _require_new(args.output)
    if not all(
        (args.engine_dir / name).is_file() for name in (PLAN_FILE, ENGINE_MANIFEST)
    ):
        write_json_atomic(
            args.output,
            {
                **_condition(assets),
                "batch_size": args.batch_size,
                "inputs_sha256": args.inputs_sha256,
                "job_id": os.getenv("TENNIS_RUN_ID"),
                "status": "not_run",
                "reason": "No published TensorRT plan and manifest. See the build receipt.",
            },
        )
        raise SystemExit(f"No Co-DINO TensorRT engine to compare. See {args.output}")
    batches, _ = _batches(
        args.inputs, args.inputs_sha256, args.batch_size, limit=PARITY_PROBE_IMAGES
    )
    receipt = _parity_identity(assets, args.engine_dir, args.batch_size)
    receipt["job_id"] = os.getenv("TENNIS_RUN_ID")
    receipt["reference_backend"] = "PT16"
    receipt["ids"] = [key for batch in batches for key in batch.ids]

    try:
        reference = dict(
            _prediction_rows(load_detector(assets, Backend.PT16, device, None), batches)
        )
        torch.cuda.empty_cache()
        detector = load_detector(assets, Backend.TRT16, device, args.engine_dir)
        candidate = dict(_prediction_rows(detector, batches))
        precision = compare_detections(reference, candidate)
        ordering = compare_detections(
            candidate, dict(_prediction_rows(detector, batches, reverse=True))
        )
        passed = precision.passed and ordering.passed
        receipt.update(
            status="passed" if passed else "failed",
            pt16_vs_trt16=asdict(precision),
            reordered_trt16=asdict(ordering),
        )
    except (OSError, RuntimeError, ValueError) as error:
        receipt.update(status="failed", error=f"{type(error).__name__}: {error}")
    write_json_atomic(args.output, receipt)
    if receipt["status"] != "passed":
        raise SystemExit(f"Co-DINO TRT16 parity failed. See {args.output}")


def _prediction_rows(
    detector: Detector,
    batches: Sequence[Batch[Sequence[ImageBGR]]],
    *,
    reverse: bool = False,
) -> Iterator[tuple[str, DetectionOutput]]:
    for batch in reversed(batches) if reverse else batches:
        ids = batch.ids[::-1] if reverse else batch.ids
        images = batch.data[::-1] if reverse else batch.data
        for key, row in zip(ids, detector(images), strict=True):
            yield key, DetectionOutput(row.boxes_xyxy, row.scores)


def _common_score_rows(rows: dict[str, DetectionOutput]) -> dict[str, DetectionOutput]:
    selected = {}
    for key, row in rows.items():
        boxes, scores = np.asarray(row.boxes_xyxy), np.asarray(row.scores)
        keep = scores >= COMMON_SCORE
        selected[key] = DetectionOutput(boxes[keep], scores[keep])
    return selected


def _precision_parity(
    args: argparse.Namespace, assets: Assets, device: torch.device
) -> None:
    _require_new(args.output)
    batches, _ = _batches(args.inputs, args.inputs_sha256, 1)
    ids = [key for batch in batches for key in batch.ids]
    if (
        len(set(ids)) != PRECISION_IMAGES
        or len(batches) != PRECISION_IMAGES
        or any(len(batch.ids) != 1 or len(batch.data) != 1 for batch in batches)
    ):
        raise ValueError(
            "CUDA precision parity requires the 96 distinct pinned images at B=1"
        )

    runs: dict[str, dict[str, int | float]] = {}
    receipt = {
        **_condition(assets),
        "runtime": _runtime(device),
        "inputs_sha256": args.inputs_sha256,
        "timing_protocol_sha256": TIMING_SHA256,
        "batch_size": 1,
        "ids": ids,
        "reference": Backend.PT32.value,
        "candidate": Backend.PT16.value,
        "common_score_cutoff": COMMON_SCORE,
        "runs": runs,
    }

    def collect(
        backend: Backend, used: Callable[[], int]
    ) -> dict[str, DetectionOutput]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = used()
        samples = [baseline]
        rows: dict[str, DetectionOutput] = {}
        stats: dict[str, int | float] = {}
        runs[backend.value] = stats
        started = perf_counter()
        try:
            _check_device_memory(baseline)
            detector = load_detector(assets, backend, device, None)
            samples.append(used())
            _check_device_memory(samples[-1])
            for key, row in _prediction_rows(detector, batches):
                rows[key] = row
                samples.append(used())
                _check_device_memory(samples[-1])
            return rows
        finally:
            stats.update(
                completed_images=len(rows),
                wall_sec=perf_counter() - started,
                torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                nvml_peak_sampled_bytes=max(samples),
                nvml_peak_sampled_delta_bytes=max(samples) - baseline,
            )

    phase = Backend.PT32.value
    try:
        with _nvml_memory(device) as used:
            reference = collect(Backend.PT32, used)
            phase = Backend.PT16.value
            candidate = collect(Backend.PT16, used)
        phase = "comparison"
        comparisons = {
            "all_person_rows": compare_detections(reference, candidate),
            "common_score_rows": compare_detections(
                _common_score_rows(reference), _common_score_rows(candidate)
            ),
        }
        receipt["comparisons"] = {
            name: asdict(result) for name, result in comparisons.items()
        }
        for result in comparisons.values():
            if result.metrics.get("invalid"):
                raise ValueError(result.reason)
        receipt["status"] = "measured"
    except (OSError, RuntimeError, ValueError) as error:
        status = Status.PARITY_UNAVAILABLE
        if isinstance(error, torch.OutOfMemoryError):
            status = Status.OOM
        elif isinstance(error, ConditionUnavailable):
            status = error.status
        receipt["status"] = "failed"
        receipt["failure"] = asdict(
            Failure(status, phase, f"{type(error).__name__}: {error}")
        )
    write_json_atomic(args.output, receipt)
    if receipt["status"] != "measured":
        raise SystemExit(
            f"Co-DINO CUDA precision parity could not complete. See {args.output}"
        )


def _cuda_limits(device: torch.device) -> None:
    props = torch.cuda.get_device_properties(device)
    free, total = torch.cuda.mem_get_info(device)
    if (props.major, props.minor) != (12, 0) or "RTX 5060 Ti" not in props.name:
        raise ValueError(
            f"Use the fixed RTX 5060 Ti for Co-DINO measurements: {props.name}"
        )
    if total - free + CUDA_ALLOCATOR_LIMIT >= DEVICE_MEMORY_LIMIT:
        raise ConditionUnavailable(
            Status.UNAVAILABLE, "Insufficient VRAM headroom for Co-DINO"
        )
    torch.cuda.set_per_process_memory_fraction(
        min(1, CUDA_ALLOCATOR_LIMIT / total), device
    )
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"


def _smoke_inputs(
    args: argparse.Namespace,
) -> tuple[Path, list[ImageBGR]]:
    manifest = _cohort(args)
    clip = next(
        clip for clip in manifest["clips"] if clip["clip_id"] == "video_000/clip_003"
    )
    record = next(row for row in clip["source_videos"] if row["camera_id"] == "cam0")
    source = pinned_file(args.source, record)
    with RandomAccessVideoReader(source) as reader:
        frames = [reader.read(frame_id) for frame_id in args.frames]
    if any(frame.shape != (*NATIVE_HW, 3) for frame in frames):
        raise ValueError("Unexpected native size in the Co-DINO smoke video")
    return source, frames


def _official_cpu_check(
    query: QueryModel, image: ImageBGR, actual: Predictions
) -> dict[str, Any]:
    mmcv = import_module("mmcv")
    resized = mmcv.imrescale(image, IMAGE_SCALE)
    normalized = mmcv.imnormalize(resized, np.array(MEAN), np.array(STD), to_rgb=True)
    padded = mmcv.impad_to_multiple(normalized, PAD_DIVISOR)
    pixels = torch.from_numpy(
        np.ascontiguousarray(padded.transpose(2, 0, 1))
    ).unsqueeze(0)
    geometry = Geometry(image.shape[:2], resized.shape[:2])
    ours, _ = preprocess([image])
    torch.testing.assert_close(pixels, ours, rtol=0, atol=0)
    with torch.inference_mode():
        (official,) = query.model.simple_test(
            pixels, [geometry.metadata(padded.shape[:2])], rescale=True
        )
    people = official[PERSON_LABEL]
    people = people[(people[:, 2:4] > people[:, :2]).all(axis=1)]
    np.testing.assert_allclose(actual.boxes_xyxy, people[:, :4], atol=0.001, rtol=1e-6)
    np.testing.assert_allclose(actual.scores, people[:, 4], atol=1e-6, rtol=1e-6)
    return {
        "person_rows": len(people),
        "preprocessing_pixel_max_abs": 0,
        "xyxy_max_abs_px": float(
            np.abs(actual.boxes_xyxy - people[:, :4]).max(initial=0)
        ),
        "score_max_abs": float(np.abs(actual.scores - people[:, 4]).max(initial=0)),
    }


def _smoke(args: argparse.Namespace, assets: Assets, device: torch.device) -> None:
    _require_new(args.output)
    media, frames = _smoke_inputs(args)
    gpu = device.type == "cuda"
    used = None
    if gpu:
        nvml = import_module("pynvml")
        nvml.nvmlInit()
        handle = nvml.nvmlDeviceGetHandleByUUID(
            str(torch.cuda.get_device_properties(device).uuid)
        )

        def used() -> int:
            return int(nvml.nvmlDeviceGetMemoryInfo(handle).used)

    receipt = {
        **_condition(assets),
        "runtime": _runtime(device),
        "backend": args.backend.value,
        "batch_size": 1,
        "source_sha256": dual_sha256(media),
        "frames": [],
        "status": "failed",
    }
    nvml_bytes = [used()] if used else []
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    try:
        start = perf_counter()
        detector = load_detector(assets, args.backend, device, None)
        assert isinstance(detector.model, QueryModel)
        if gpu:
            torch.cuda.synchronize(device)
        receipt["load_sec"] = perf_counter() - start
        receipt["parameters"] = sum(
            parameter.numel() for parameter in detector.model.parameters()
        )
        for frame_id, image in zip(args.frames, frames, strict=True):
            start = perf_counter()
            (row,) = detector([image])
            if gpu:
                torch.cuda.synchronize(device)
            elapsed = 1000 * (perf_counter() - start)
            if used:
                nvml_bytes.append(used())
                if nvml_bytes[-1] > DEVICE_MEMORY_LIMIT:
                    raise RuntimeError(
                        f"Co-DINO smoke exceeded the 14 GiB limit: {nvml_bytes[-1]} bytes"
                    )
            receipt["frames"].append(
                {
                    "frame_id": frame_id,
                    "wall_ms": elapsed,
                    "image_sha256": sha256(image.tobytes()).hexdigest(),
                    "boxes": row.boxes_xyxy.tolist(),
                    "scores": row.scores.tolist(),
                }
            )
            if args.official_check:
                receipt["official_cpu_check"] = _official_cpu_check(
                    detector.model, image, row
                )
        receipt["status"] = "passed"
    except (AssertionError, OSError, RuntimeError, ValueError) as error:
        receipt["error"] = f"{type(error).__name__}: {error}"
    finally:
        receipt["host_peak_rss_kib"] = resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
        if used:
            receipt["torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(
                device
            )
            receipt["torch_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(
                device
            )
            receipt["nvml_peak_sampled_bytes"] = max(nvml_bytes)
            receipt["nvml_peak_sampled_delta_bytes"] = max(nvml_bytes) - nvml_bytes[0]
            nvml.nvmlShutdown()
    write_json_atomic(args.output, receipt)
    if receipt["status"] != "passed":
        raise SystemExit(f"{receipt['error']}. See {args.output}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", choices=RELEASES, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    commands = parser.add_subparsers(dest="mode", required=True)
    modes = {
        mode: commands.add_parser(mode)
        for mode in (
            "assets",
            "smoke",
            "accuracy",
            "speed",
            "export",
            "build",
            "parity",
            "precision-parity",
        )
    }
    for mode in ("smoke", "accuracy", "speed", "build", "parity", "precision-parity"):
        modes[mode].add_argument("--device", type=torch.device, required=True)
    for mode in ("smoke", "accuracy", "speed"):
        backends = ("PT32", "PT16") if mode == "smoke" else ("PT16", "TRT16")
        modes[mode].add_argument(
            "--backend",
            type=lambda x: Backend(x.upper()),
            choices=backends,
            required=True,
        )
        modes[mode].add_argument("--output", type=Path, required=True)
    for mode in ("accuracy", "speed"):
        modes[mode].add_argument("--parity", type=Path)
        modes[mode].add_argument(
            "--parity-failed-diagnostic",
            action="store_true",
            help="Measure this B=1 TRT16 plan as a diagnostic using its failed --parity receipt",
        )
        modes[mode].add_argument(
            "--parity-not-evaluated-reason",
            choices=(PT32_NOT_MEASURED,),
            default=PT32_NOT_MEASURED,
        )
        modes[mode].add_argument("--engine-dir", type=Path)
    for mode in ("accuracy", "smoke"):
        modes[mode].add_argument("--source", type=Path, required=True)
        modes[mode].add_argument("--benchmark", type=Path, required=True)
        modes[mode].add_argument("--manifest-sha256", default=COHORT_SHA256)
    for mode in ("speed", "parity", "precision-parity"):
        modes[mode].add_argument("--inputs", type=Path, required=True)
        modes[mode].add_argument("--inputs-sha256", default=SPEED_SHA256)
    for mode in ("speed", "export", "build", "parity"):
        modes[mode].add_argument("--batch-size", default=1, type=int, choices=(1, 2))
    for mode in ("export", "build", "parity"):
        modes[mode].add_argument("--engine-dir", type=Path, required=True)
    for mode in ("export", "build"):
        modes[mode].add_argument("--receipt", type=Path, required=True)
    modes["export"].add_argument(
        "--query-head-source", type=Path, help="Extract the Swin-L B=1 diagnostic graph"
    )
    for mode in ("parity", "precision-parity"):
        modes[mode].add_argument("--output", type=Path, required=True)
    modes["smoke"].add_argument("--frames", type=int, nargs="+", default=[120])
    modes["smoke"].add_argument("--official-check", action="store_true")
    modes["speed"].add_argument("--conversion", type=Path, action="append", default=[])
    modes["build"].add_argument("--workspace-gib", type=float, default=1.0)
    modes["build"].add_argument(
        "--diagnostic-optimization-level",
        type=int,
        choices=(0, 3),
        help="Enable verbose TensorRT logging and a 14-minute limit for this build",
    )
    modes["build"].add_argument(
        "--diagnostic-query-head",
        action="store_true",
        help="Build the extracted query-head graph with a diagnostic optimization level",
    )
    modes["build"].add_argument(
        "--build-worker", action="store_true", help=argparse.SUPPRESS
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    assets = Assets(args.model_id, args.upstream, args.weights)
    if args.mode != "export" or args.query_head_source is None:
        assets.verify()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    if args.mode == "assets":
        print(json.dumps(_condition(assets), indent=2))
        return
    if args.mode == "export":
        _require_new(args.receipt)

        def export() -> None:
            if args.query_head_source is None:
                _export(assets, args.engine_dir, args.batch_size)
            else:
                _export_query_head(
                    assets, args.engine_dir, args.query_head_source, args.batch_size
                )

        result = measure_conversion(
            Conversion.ONNX_EXPORT,
            export,
        )
    else:
        device = args.device
        if args.mode == "smoke":
            if not 1 <= len(args.frames) <= 12 or len(set(args.frames)) != len(
                args.frames
            ):
                raise ValueError("Co-DINO smoke accepts one to twelve distinct frames")
            if args.backend is Backend.PT32 and device.type != "cpu":
                raise ValueError("PT32 is restricted to the Co-DINO CPU smoke")
            if args.backend is Backend.PT16 and device.type != "cuda":
                raise ValueError("PT16 Co-DINO smoke requires CUDA")
            if args.official_check and (device.type != "cpu" or len(args.frames) != 1):
                raise ValueError(
                    "Official CPU comparison is restricted to one CPU smoke frame"
                )
        if device.type == "cuda":
            if not os.getenv("TENNIS_RUN_ID"):
                raise ValueError("Run CUDA operations in the shared training queue")
            if args.mode == "build" and not args.build_worker:
                _build_with_resource_guard(args, assets, device)
                return
            if args.mode != "build":
                _cuda_limits(device)
        elif (args.mode, device.type) != ("smoke", "cpu"):
            raise ValueError("This Co-DINO command requires CUDA")
        if args.mode == "build":
            _require_new(args.receipt)

            def build() -> None:
                _cuda_limits(device)
                _build(args, assets, device)

            result = measure_conversion(
                Conversion.ENGINE_BUILD,
                build,
                device=device,
            )
        else:
            commands = {
                "accuracy": _accuracy,
                "speed": _speed,
                "smoke": _smoke,
                "parity": _parity,
                "precision-parity": _precision_parity,
            }
            commands[args.mode](args, assets, device)
            return
    write_json_atomic(args.receipt, asdict(result))
    if result.failure is not None:
        raise SystemExit(result.failure.message)


if __name__ == "__main__":
    main()

"""Run Meta's ViT-7B/16 Plain-DETR on the fixed Meiji detection cohort."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Protocol, TypeAlias, TypeVar
from zipfile import is_zipfile

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from torch import nn
from torchvision.transforms import functional as vision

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
    BenchmarkProtocol,
    ConditionUnavailable,
    ParityStatus,
    Stage,
    Status,
    benchmark,
)
from src.utils.inference_benchmark_inputs import (
    PinnedBenchmarkInputs,
    timed_batch_sha256,
)
from src.utils.io import write_json_atomic
from src.utils.video.reader import RandomAccessVideoReader

UPSTREAM_COMMIT = "6876159a11b4df116f30f667f8c9888617df0751"
MODEL_ID = "dinov3-vit7b16-de"
BACKBONE_FILE = "dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth"
HEAD_FILE = "dinov3_vit7b16_coco2017_detr_head-b0235ff7.pth"
ACCURACY_SHA256 = "3dc496513380a39d4511ff7f8711f4192eababa5109f6a0506f88a60baa70580"
SPEED_SHA256 = "64c74d75e5f1afe869911f1620b9c8e8a793fc4c4e4ac830f4abd97b21fb1a62"
TIMING_SHA256 = "39e362cb87c7c373f8c1ad25e5e28025aab89b1467be21ca3139c2fb456136a2"
SHORT_SIDE = 2048
PATCH_SIZE = 16
WINDOW_GRID = 3
WINDOW_FEATURE_CHANNELS = 4 * 4096
NUM_CLASSES = 91
NUM_QUERIES = 1500
PERSON_ID = 1
NATIVE_HW = (1080, 1920)
BACKBONE_PARAMETERS = 6_716_043_264
HEAD_PARAMETERS = 129_070_745
FP16_STATE_BYTES = (BACKBONE_PARAMETERS + HEAD_PARAMETERS) * 2 + 32 * 4
BACKBONE_NAME = "backbone.0._backbone.backbone"
PT32_NOT_MEASURED = "PT32計測はスコープ外（ユーザー判断 2026-11-25）"
TRT16_UNAVAILABLE = (
    "TRT16 requires a verified export, engine and parity result for the official "
    "2048-pixel detector; none is available for this configuration"
)
GIB = 1024**3
_RUNS = Path(__file__).resolve().parents[1]

ImageBGR: TypeAlias = NDArray[np.uint8]
TensorRows: TypeAlias = Mapping[str, torch.Tensor]
Value = TypeVar("Value")


class Stages(Protocol):
    def stage(self, stage: Stage, operation: Callable[[], Value]) -> Value: ...

    def measure_forward(
        self, backend: Backend, operation: Callable[[], Value]
    ) -> Value: ...


class DirectStages:
    def stage(self, stage: Stage, operation: Callable[[], Value]) -> Value:
        return operation()

    def measure_forward(
        self, backend: Backend, operation: Callable[[], Value]
    ) -> Value:
        return operation()


_DIRECT = DirectStages()


def verify_upstream(path: Path) -> None:
    git = ["git", "-C", str(path.resolve(strict=True))]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(
        [*git, "status", "--porcelain", "--untracked-files=all"], text=True
    )
    if head != UPSTREAM_COMMIT or changes:
        raise ValueError(f"Expected a clean DINOv3 checkout at {UPSTREAM_COMMIT}")


def upstream_module(path: Path, name: str) -> ModuleType:
    root = path.resolve(strict=True)

    def check(module: ModuleType) -> None:
        if module.__file__ is None or not Path(
            module.__file__
        ).resolve().is_relative_to(root):
            raise RuntimeError(f"A different {module.__name__} package is loaded")

    sys.path.insert(0, str(root))
    try:
        check(import_module("dinov3"))
        module = import_module(f"dinov3.{name}")
        check(module)
        return module
    finally:
        sys.path.pop(0)


@dataclass(frozen=True)
class Assets:
    upstream: Path
    backbone_weights: Path
    head_weights: Path
    backbone_sha256: str
    head_sha256: str

    @property
    def model_id(self) -> str:
        return MODEL_ID

    @property
    def weights(self) -> dict[str, Path]:
        return {"backbone": self.backbone_weights, "head": self.head_weights}

    @property
    def weight_sha256(self) -> dict[str, str]:
        return {"backbone": self.backbone_sha256, "head": self.head_sha256}

    def verify(self) -> None:
        verify_upstream(self.upstream)
        for path, filename, digest in (
            (self.backbone_weights, BACKBONE_FILE, self.backbone_sha256),
            (self.head_weights, HEAD_FILE, self.head_sha256),
        ):
            prefix = Path(filename).stem.rsplit("-", 1)[1]
            if path.name != filename:
                raise ValueError(f"Expected the official filename {filename}: {path}")
            if not re.fullmatch(r"[0-9a-f]{64}", digest) or not digest.startswith(
                prefix
            ):
                raise ValueError(f"Expected the full SHA-256 beginning with {prefix}")
            if not path.is_file():
                raise FileNotFoundError(f"Official DINOv3 weight is missing: {path}")
            if dual_sha256(path) != digest:
                raise ValueError(f"DINOv3 weight SHA-256 mismatch: {path}")


@dataclass(frozen=True)
class ModelParts:
    detector: nn.Module
    postprocessor: nn.Module

    @property
    def backbone(self) -> nn.Module:
        return self.detector.get_submodule(BACKBONE_NAME)

    def checkpoint_targets(self) -> tuple[TensorRows, TensorRows]:
        return self.backbone.state_dict(keep_vars=True), {
            key: tensor
            for key, tensor in self.detector.state_dict(keep_vars=True).items()
            if not key.startswith(f"{BACKBONE_NAME}.")
        }


def build_official(upstream: Path) -> ModelParts:
    verify_upstream(upstream)
    hub = upstream_module(upstream, "hub.detectors")
    with torch.device("meta"):
        model = hub.dinov3_vit7b16_de(pretrained=False).eval()
    parts = ModelParts(model.detector, model.postprocessor)
    if (
        sum(p.numel() for p in parts.backbone.parameters()) != BACKBONE_PARAMETERS
        or sum(p.numel() for p in parts.detector.parameters())
        != BACKBONE_PARAMETERS + HEAD_PARAMETERS
        or model.detector.num_queries != NUM_QUERIES
        or model.postprocessor.topk != NUM_QUERIES
        or not model.postprocessor.reparam
    ):
        raise ValueError("DINOv3 model differs from the pinned inference configuration")
    return parts


def read_checkpoint(path: Path, *, head: bool) -> TensorRows:
    if not is_zipfile(path):
        raise ValueError(f"A ZIP-format torch checkpoint is required for mmap: {path}")
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    if head:
        if not isinstance(state, dict) or "model" not in state:
            raise ValueError(
                f"The official head must contain a 'model' state dict: {path}"
            )
        state = state["model"]
    if not isinstance(state, dict) or any(
        not isinstance(key, str) or not isinstance(value, torch.Tensor)
        for key, value in state.items()
    ):
        raise ValueError(f"Expected a tensor state dictionary: {path}")
    return dict(state)


def checkpoint_keys(
    targets: TensorRows, weights: TensorRows, part: str
) -> tuple[str, ...]:
    unexpected = sorted(weights.keys() - targets.keys())
    if unexpected:
        raise ValueError(f"Unexpected {part} checkpoint keys: {unexpected[:8]}")

    # The hub exposes the exact same class/box heads at two module paths.
    expected = {id(tensor): key for key, tensor in targets.items()}
    supplied: dict[int, str] = {}
    for key, value in weights.items():
        target = targets[key]
        if (
            value.shape != target.shape
            or value.layout != torch.strided
            or value.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        ):
            raise ValueError(
                f"Invalid {part} checkpoint tensor {key}: {value.shape}, {value.dtype}"
            )
        previous = supplied.setdefault(id(target), key)
        if key != previous and (
            value.dtype != weights[previous].dtype
            or not torch.equal(value, weights[previous])
        ):
            raise ValueError(
                f"Conflicting {part} checkpoint aliases: {previous}, {key}"
            )
    missing = sorted(expected[tensor] for tensor in expected.keys() - supplied.keys())
    if missing:
        raise ValueError(f"Missing {part} checkpoint keys: {missing[:8]}")
    return tuple(supplied.values())


def materialize(
    parts: ModelParts,
    backbone: TensorRows,
    head: TensorRows,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    backbone_targets, head_targets = parts.checkpoint_targets()
    backbone_keys = checkpoint_keys(backbone_targets, backbone, "backbone")
    head_keys = checkpoint_keys(head_targets, head, "head")
    with torch.no_grad():
        parts.detector.to(dtype=dtype)
        parts.backbone.get_submodule("rope_embed").float()
        parts.detector.to_empty(device=device)
        backbone_targets, head_targets = parts.checkpoint_targets()
        for targets, state, keys in (
            (backbone_targets, backbone, backbone_keys),
            (head_targets, head, head_keys),
        ):
            for key in keys:
                destination = targets[key]
                # Convert one CPU tensor from the mmap at a time, then copy directly.
                converted = state[key].to(dtype=destination.dtype)
                if not torch.isfinite(converted).all().item():
                    raise ValueError(
                        f"Non-finite DINOv3 weight after {destination.dtype} conversion: {key}"
                    )
                destination.copy_(converted)
    parts.detector.eval()


def resized_hw(
    height: int, width: int, short_side: int = SHORT_SIDE
) -> tuple[int, int]:
    if min(height, width) <= 0 or short_side < WINDOW_GRID * PATCH_SIZE:
        raise ValueError(
            "Positive image dimensions and at least three short-side patches are required"
        )
    divisor = min(height, width) * PATCH_SIZE
    return (
        ((height * short_side + divisor - 1) // divisor) * PATCH_SIZE,
        ((width * short_side + divisor - 1) // divisor) * PATCH_SIZE,
    )


def prepare_images(
    rows: Sequence[ImageBGR], short_side: int = SHORT_SIDE
) -> tuple[list[torch.Tensor], NDArray[np.int64], NDArray[np.int64]]:
    pixels, original, resized = [], [], []
    for image in rows:
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("DINOv3 expects HWC BGR uint8 images with three channels")
        height, width = image.shape[:2]
        new_h, new_w = resized_hw(height, width, short_side)
        rgb = Image.fromarray(np.ascontiguousarray(image[..., ::-1]))
        rgb = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
        pixels.append(
            vision.normalize(
                vision.to_tensor(rgb), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
            )
        )
        original.append((height, width))
        resized.append((new_h, new_w))
    return (
        pixels,
        np.asarray(original, dtype=np.int64).reshape(-1, 2),
        np.asarray(resized, dtype=np.int64).reshape(-1, 2),
    )


def person_predictions(
    boxes: NDArray[np.floating],
    labels: NDArray[np.integer],
    scores: NDArray[np.floating],
    height: int,
    width: int,
) -> Predictions:
    if (
        labels.ndim != 1
        or boxes.shape != (len(labels), 4)
        or labels.shape != scores.shape
    ):
        raise ValueError("DINOv3 detection rows are misaligned")
    if (
        not np.isfinite(boxes).all()
        or not np.isfinite(scores).all()
        or ((scores < 0) | (scores > 1)).any()
        or not np.issubdtype(labels.dtype, np.integer)
        or ((labels < 0) | (labels >= NUM_CLASSES)).any()
    ):
        raise ValueError("Invalid DINOv3 deployment output")
    people = labels == PERSON_ID
    clipped = np.clip(boxes[people], 0, (width, height, width, height)).astype(
        np.float32
    )
    positive = (clipped[:, 2:] > clipped[:, :2]).all(axis=1)
    return Predictions(clipped[positive], scores[people][positive].astype(np.float32))


def cuda_bytes_lower_bound(hw: tuple[int, int], batch_size: int) -> int:
    h, w = (size // PATCH_SIZE for size in hw)
    global_tokens = ((h + WINDOW_GRID - 1) // WINDOW_GRID) * (
        (w + WINDOW_GRID - 1) // WINDOW_GRID
    )
    # At the final cat, the nine window outputs, stitched windows, upsampled
    # global features, low-resolution global features, and cat output coexist.
    return FP16_STATE_BYTES + batch_size * 2 * WINDOW_FEATURE_CHANNELS * (
        5 * h * w + global_tokens
    )


def require_capacity(available: int, hw: tuple[int, int], batch_size: int) -> None:
    required = cuda_bytes_lower_bound(hw, batch_size)
    if required >= available:
        raise ConditionUnavailable(
            Status.UNAVAILABLE,
            f"PT16 B{batch_size} at {hw[0]}x{hw[1]} requires at least {required / GIB:.2f} GiB "
            f"of tensors; preflight CUDA budget is {available / GIB:.2f} GiB",
        )


@dataclass
class Detector:
    backend: Backend
    device: torch.device
    model: nn.Module
    postprocessor: nn.Module
    short_side: int = SHORT_SIDE
    num_queries: int = NUM_QUERIES
    cuda_budget_bytes: int | None = None

    def forward(self, pixels: list[torch.Tensor]) -> TensorRows:
        with (
            torch.no_grad(),
            torch.autocast(
                self.device.type,
                dtype=torch.float16,
                enabled=self.backend is Backend.PT16,
            ),
        ):
            output = self.model(pixels)
        return {
            "pred_logits": output["pred_logits"],
            "pred_boxes": output["pred_boxes"],
        }

    def decode(
        self, output: TensorRows, resized: torch.Tensor, original: torch.Tensor
    ) -> tuple[Sequence[TensorRows], torch.Tensor]:
        logits, boxes = output["pred_logits"].float(), output["pred_boxes"].float()
        if logits.shape != (
            len(original),
            self.num_queries,
            NUM_CLASSES,
        ) or boxes.shape != (len(original), self.num_queries, 4):
            raise ValueError(
                "DINOv3 raw output differs from the batch/query/class contract"
            )
        finite = torch.isfinite(logits).all() & torch.isfinite(boxes).all()
        decoded: Sequence[TensorRows] = self.postprocessor(
            {"pred_logits": logits, "pred_boxes": boxes}, resized, original
        )
        return decoded, finite

    def __call__(
        self, rows: Sequence[ImageBGR], stages: Stages = _DIRECT
    ) -> list[Predictions]:
        if not rows:
            return []
        pixels_cpu, original_hw, resized_hw_rows = stages.stage(
            Stage.PREPROCESS, lambda: prepare_images(rows, self.short_side)
        )
        if self.cuda_budget_bytes is not None:
            h, w = resized_hw_rows.max(axis=0).tolist()
            require_capacity(self.cuda_budget_bytes, (h, w), len(rows))
        pixels, resized, original = stages.stage(
            Stage.H2D,
            lambda: (
                [image.to(self.device) for image in pixels_cpu],
                torch.from_numpy(resized_hw_rows).to(self.device),
                torch.from_numpy(original_hw).to(self.device),
            ),
        )
        output = stages.measure_forward(self.backend, lambda: self.forward(pixels))
        decoded, finite = stages.stage(
            Stage.POSTPROCESS, lambda: self.decode(output, resized, original)
        )

        def fetch_rows() -> list[
            tuple[NDArray[np.floating], NDArray[np.integer], NDArray[np.floating]]
        ]:
            if not finite.item():
                raise ValueError("Non-finite DINOv3 raw logits or boxes")
            return [
                (
                    row["boxes"].cpu().numpy(),
                    row["labels"].cpu().numpy(),
                    row["scores"].cpu().numpy(),
                )
                for row in decoded
            ]

        host_rows = stages.stage(Stage.D2H, fetch_rows)
        return stages.stage(
            Stage.POSTPROCESS,
            lambda: [
                person_predictions(boxes, labels, scores, height, width)
                for (boxes, labels, scores), (height, width) in zip(
                    host_rows, original_hw.tolist(), strict=True
                )
            ],
        )


def load_detector(
    assets: Assets,
    backend: Backend,
    device: torch.device,
    engine_dir: Path | None,
    *,
    batch_size: int = 1,
    memory_limit_gib: float | None = None,
) -> Detector:
    """Load local files previously checked by Assets.verify()."""
    if backend is Backend.TRT16:
        raise ConditionUnavailable(Status.UNSUPPORTED, TRT16_UNAVAILABLE)
    if backend is not Backend.PT16 or device.type != "cuda" or engine_dir is not None:
        raise ValueError(
            "The weighted detector requires PT16 on CUDA with no TensorRT engine"
        )

    free, total = torch.cuda.mem_get_info(device)
    limit = total if memory_limit_gib is None else int(memory_limit_gib * GIB)
    if not 0 < limit <= total:
        raise ValueError(
            "CUDA allocator limit must be positive and at most the device capacity"
        )
    budget = min(free, limit)
    require_capacity(budget, resized_hw(*NATIVE_HW), batch_size)
    if memory_limit_gib is not None:
        torch.cuda.set_per_process_memory_fraction(limit / total, device)
    parts = build_official(assets.upstream)
    materialize(
        parts,
        read_checkpoint(assets.backbone_weights, head=False),
        read_checkpoint(assets.head_weights, head=True),
        device,
        torch.float16,
    )
    return Detector(
        backend, device, parts.detector, parts.postprocessor, cuda_budget_bytes=budget
    )


def benchmark_adapter(
    assets: Assets,
    backend: Backend,
    device: torch.device,
    engine_dir: Path | None,
    *,
    batch_size: int = 1,
    memory_limit_gib: float | None = None,
) -> BenchmarkAdapter[Sequence[ImageBGR], list[Predictions]]:
    if backend is Backend.TRT16:
        raise ConditionUnavailable(Status.UNSUPPORTED, TRT16_UNAVAILABLE)

    def load() -> Callable[[Sequence[ImageBGR], Stages], list[Predictions]]:
        detector = load_detector(
            assets,
            backend,
            device,
            engine_dir,
            batch_size=batch_size,
            memory_limit_gib=memory_limit_gib,
        )

        def run(rows: Sequence[ImageBGR], stages: Stages) -> list[Predictions]:
            try:
                return detector(rows, stages)
            except ValueError as error:
                raise ConditionUnavailable(Status.UNAVAILABLE, str(error)) from error

        return run

    return BenchmarkAdapter(backend, load, assets.weights)


def settings() -> dict[str, object]:
    return {
        "upstream_commit": UPSTREAM_COMMIT,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "input_hw": list(resized_hw(*NATIVE_HW)),
        "short_side": SHORT_SIDE,
        "resize": "PIL bilinear, patch-multiple rounding",
        "windows_per_axis": WINDOW_GRID,
        "num_queries": NUM_QUERIES,
        "tta": False,
        "weight_dtype": "float16",
        "pytorch_autocast_fp16": True,
        "postprocessor": "official PyTorch FP32 sigmoid/global top-k, reparam",
        "min_detection_score": None,
    }


def accuracy(args: argparse.Namespace, assets: Assets) -> None:
    manifest = load_manifest(args.benchmark, expected_sha256=ACCURACY_SHA256)
    source_sha = manifest["source_benchmark"]["manifest_sha256"]
    pinned_file(args.source, {"path": "manifest.json", "sha256": source_sha})
    references = load_reference_frames(args.benchmark, expected_sha256=ACCURACY_SHA256)
    detector = load_detector(
        assets,
        args.backend,
        args.device,
        args.engine_dir,
        memory_limit_gib=args.cuda_memory_limit_gib,
    )
    rows = import_module(
        "knowledge.runs.run-meiji-player-model-comparison.prediction_rows"
    )
    header = rows.PredictionHeader(
        manifest["benchmark_id"], ACCURACY_SHA256, assets.model_id, "pt16", False
    )
    predictions = {}
    for clip in manifest["clips"]:
        clip_id = clip["clip_id"]
        if (clip["height"], clip["width"]) != NATIVE_HW:
            raise ValueError(
                f"Unexpected native size in the accuracy manifest: {clip_id}"
            )
        for video in clip["source_videos"]:
            media = pinned_file(args.source, video)
            camera = video["camera_id"]
            print(f"{assets.model_id} {args.backend} {clip_id} {camera}", flush=True)
            with RandomAccessVideoReader(media) as reader:
                for frame in clip["evaluation_frames"]:
                    image = reader.read(frame)
                    if image.shape != (*NATIVE_HW, 3):
                        raise ValueError(
                            f"Unexpected native frame size: {clip_id} {camera} {frame}"
                        )
                    (prediction,) = detector([image])
                    predictions[FrameKey(clip_id, camera, frame)] = prediction

    path = args.output / "predictions.jsonl"
    score = score_players(references, predictions)
    rows.write_predictions(path, header, predictions, expected_frames=references)
    write_json_atomic(
        args.output / "accuracy.json",
        {
            "condition": header.as_json(),
            "source_manifest_sha256": source_sha,
            "weight_sha256": assets.weight_sha256,
            "upstream_commit": UPSTREAM_COMMIT,
            "settings": settings(),
            "runtime": {
                "job_id": os.environ["TENNIS_RUN_ID"],
                "gpu": torch.cuda.get_device_name(args.device),
                "device": str(args.device),
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "batch_size": 1,
                "tf32": False,
                "cuda_memory_limit_gib": args.cuda_memory_limit_gib,
            },
            "engine_sha256": None,
            "predictions_sha256": dual_sha256(path),
            "parity_status": ParityStatus.NOT_EVALUATED,
            "parity_not_evaluated_reason": PT32_NOT_MEASURED,
            "score": score,
        },
    )


def speed(args: argparse.Namespace, assets: Assets) -> None:
    pins = PinnedBenchmarkInputs(
        args.inputs,
        _RUNS / "run-person-model-speed-baseline/timing-protocol.json",
        manifest_sha256=SPEED_SHA256,
        timing_sha256=TIMING_SHA256,
    )
    schedule = pins.schedule("frames", args.batch_size)
    ids = schedule.batch_ids
    protocol = schedule.protocol
    digest = schedule.timed_ids_sha256
    if args.mode == "smoke":
        ids = ids[:1]
        protocol = BenchmarkProtocol(
            batch_sizes=(1,), warmup=1, iterations_per_block=1, blocks=1
        )
        digest = timed_batch_sha256(ids, 1)
    index = {row["id"]: row for row in pins.rows("frames")}
    images: dict[str, ImageBGR] = {}
    for frame in (frame for batch in ids for frame in batch):
        path = pins.verified_asset(index[frame])
        image = np.load(path, allow_pickle=False)
        if image.dtype != np.uint8 or image.shape != (*NATIVE_HW, 3):
            raise ValueError(f"Unexpected pinned BGR frame size or dtype: {path}")
        images[frame] = image
    batches: list[Batch[Sequence[ImageBGR]]] = [
        Batch(batch, tuple(images[key] for key in batch), processed_items=len(batch))
        for batch in ids
    ]
    if args.mode == "speed":
        schedule.require_batches([batch.ids for batch in batches])
    case = BenchmarkCase(
        assets.model_id,
        args.backend,
        args.batch_size,
        "image",
        pins.manifest_sha256,
        settings()
        | {
            "dataset_id": pins.manifest["id"],
            "input_decode": "predecoded BGR",
            "cuda_stream": "non-default",
            "timing_protocol_sha256": pins.timing_sha256,
            "timed_input_ids_sha256": digest,
            "host_threads": torch.get_num_threads(),
            "opencv_threads": cv2.getNumThreads(),
            "cuda_memory_limit_gib": args.cuda_memory_limit_gib,
            "smoke": args.mode == "smoke",
        },
    )
    report = benchmark(
        case,
        batches,
        {
            args.backend: benchmark_adapter(
                assets,
                args.backend,
                args.device,
                args.engine_dir,
                batch_size=args.batch_size,
                memory_limit_gib=args.cuda_memory_limit_gib,
            )
        },
        device=args.device,
        dedicated_stream=True,
        protocol=protocol,
        parity_not_evaluated_reason=PT32_NOT_MEASURED,
    )
    write_json_atomic(
        args.output / f"{args.mode}-b{args.batch_size}.json", report.to_dict()
    )
    if report.failure is not None:
        raise SystemExit(report.failure.message)


def inspect(upstream: Path, assets: Assets | None = None) -> dict[str, object]:
    parts = build_official(upstream)
    backbone_targets, head_targets = parts.checkpoint_targets()

    def count(tensors: TensorRows) -> int:
        return sum(
            tensor.numel()
            for tensor in {id(value): value for value in tensors.values()}.values()
        )

    report: dict[str, object] = {
        "upstream_commit": UPSTREAM_COMMIT,
        "parameters": {
            "backbone": BACKBONE_PARAMETERS,
            "head": HEAD_PARAMETERS,
            "total": BACKBONE_PARAMETERS + HEAD_PARAMETERS,
        },
        "fp32_state_tensor_bytes": {
            "backbone": 4 * count(backbone_targets),
            "head": 4 * count(head_targets),
        },
        "fp16_runtime_state_bytes": FP16_STATE_BYTES,
        "input_hw": resized_hw(*NATIVE_HW),
        "pt16_cuda_bytes_lower_bound": {
            batch: cuda_bytes_lower_bound(resized_hw(*NATIVE_HW), batch)
            for batch in (1, 2)
        },
    }
    if assets is not None:
        received = {}
        for part, targets in (("backbone", backbone_targets), ("head", head_targets)):
            path = assets.weights[part]
            state = read_checkpoint(path, head=part == "head")
            keys = checkpoint_keys(targets, state, part)
            dtypes: Counter[str] = Counter()
            for key in keys:
                tensor = state[key]
                dtypes[str(tensor.dtype)] += tensor.numel()
            received[part] = {
                "filename": path.name,
                "bytes": path.stat().st_size,
                "sha256": assets.weight_sha256[part],
                "elements_by_dtype": dict(dtypes),
            }
        report["received_weights"] = received
    return report


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--backbone-weights", type=Path)
    cli.add_argument("--head-weights", type=Path)
    cli.add_argument("--backbone-sha256")
    cli.add_argument("--head-sha256")
    modes = cli.add_subparsers(dest="mode", required=True)
    modes.add_parser(
        "inspect", help="count the official architecture on the meta device"
    )
    modes.add_parser(
        "verify", help="verify both local checkpoints and their key coverage on CPU"
    )
    evaluation = modes.add_parser("accuracy")
    evaluation.add_argument("--benchmark", type=Path, required=True)
    evaluation.add_argument("--source", type=Path, required=True)
    timing = modes.add_parser("speed")
    timing.add_argument("--batch-size", type=int, choices=(1, 2), required=True)
    smoke = modes.add_parser(
        "smoke", help="use one pinned frame for a short CUDA check"
    )
    smoke.set_defaults(batch_size=1)
    for mode in (timing, smoke):
        mode.add_argument("--inputs", type=Path, required=True)
    for mode in (evaluation, timing, smoke):
        mode.add_argument("--output", type=Path, required=True)
        mode.add_argument("--device", type=torch.device, required=True)
        mode.add_argument(
            "--backend",
            type=lambda value: Backend(value.upper()),
            choices=(Backend.PT16, Backend.TRT16),
            required=True,
        )
        mode.add_argument("--engine-dir", type=Path)
        mode.add_argument("--cuda-memory-limit-gib", type=float)
    return cli


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    if args.mode == "inspect":
        print(json.dumps(inspect(args.upstream), indent=2))
        return
    if getattr(args, "backend", None) is Backend.TRT16:
        cli.error(TRT16_UNAVAILABLE)
    if args.mode != "verify" and (
        args.device.type != "cuda" or not os.environ.get("TENNIS_RUN_ID")
    ):
        cli.error("Run this CUDA command in the shared training queue")
    if not all(
        (
            args.backbone_weights,
            args.head_weights,
            args.backbone_sha256,
            args.head_sha256,
        )
    ):
        cli.error(
            "Both local checkpoint paths and their full SHA-256 digests are required"
        )
    assets = Assets(
        args.upstream,
        args.backbone_weights,
        args.head_weights,
        args.backbone_sha256,
        args.head_sha256,
    )
    assets.verify()
    if args.mode == "verify":
        print(json.dumps(inspect(args.upstream, assets), indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    if repro := os.environ.get("TENNIS_REPRO_DIR"):
        (Path(repro) / "output_dir.txt").write_text(
            str(args.output.resolve()) + "\n", encoding="utf-8"
        )
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    if args.mode == "accuracy":
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        accuracy(args, assets)
    else:
        speed(args, assets)


if __name__ == "__main__":
    main()

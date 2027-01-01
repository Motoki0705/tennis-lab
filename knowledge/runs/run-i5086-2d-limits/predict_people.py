"""YOLOv8x・RF-DETR-L・DINO（COCO 重み）の人物矩形を保存する。

1 映像 1 npz: offsets[N+1], boxes(xyxy, 元画素), scores, frames（推論したコマ番号）。
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
from predict_ball import listed_videos, meiji_videos
from torchvision.transforms import functional

from src.submodules.models.dino.architecture import (
    DINO_IMAGE_MEAN,
    DINO_IMAGE_STD,
    dino_resized_shape,
)
from src.submodules.models.dino.person_detector import (
    DinoPersonDetector,
    DinoPreparedFrame,
    PersonDetectionRequest,
)
from src.submodules.models.rfdetr.person_detector import RFDetrPersonDetector
from src.utils.models.tensorrt_artifacts import EngineBundle
from src.utils.video.prefetch import prefetched

Detector = Callable[[list[np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]


def yolo_engine(size: int, root: Path, floor: float, folder: Path) -> Detector:
    """ultralytics の predict と同じ前処理・復号・NMS を、TensorRT エンジンの出力に FP32 で行う。"""
    from engines import Engine
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import nms, ops

    engine = Engine(folder / f"yolov8x-{size}")
    head = YOLO(root / "ckpt/yolo/yolov8x.pt").model.float().eval().model[-1].cuda()
    letterbox = LetterBox(size, auto=True, stride=32)

    @torch.inference_mode()
    def detect(images: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        result = []
        for first in range(0, len(images), engine.batch):
            part = images[first : first + engine.batch]
            pixels = torch.from_numpy(np.stack([letterbox(image=image) for image in part])).cuda()
            pixels = pixels.permute(0, 3, 1, 2).flip(1).contiguous().float().div_(255)
            height, width = pixels.shape[2:]
            features = [pixels.new_empty((len(part), 1, height // stride, width // stride)) for stride in (8, 16, 32)]
            decoded = head._inference({**engine(pixels), "feats": features})
            found = nms.non_max_suppression(decoded, floor, 0.7, [0], False, max_det=300, max_time_img=3600.0)
            for boxes, image in zip(found, part, strict=True):
                corners = ops.scale_boxes((height, width), boxes[:, :4], image.shape)
                result.append((corners.cpu().numpy(), boxes[:, 4].cpu().numpy()))
        return result

    return detect


def build(name: str, root: Path, floor: float, engines: Path | None) -> tuple[Detector, dict[str, object]]:
    if engines and name.startswith("yolov8x"):
        size = int(name.split("-")[1])
        return yolo_engine(size, root, floor, engines), {"imgsz": size, "nms_iou": 0.7, "precision": "trt-fp16"}
    if name.startswith("yolov8x"):
        from ultralytics import YOLO
        from ultralytics.utils import nms

        # 既定の NMS は時間切れになると、バッチの残りの画像を「検出なし」で返す。結果が処理速度で変わらないよう外す。
        nms.non_max_suppression = partial(nms.non_max_suppression, max_time_img=3600.0)
        size = int(name.split("-")[1])
        settings = {"imgsz": size, "nms_iou": 0.7, "nms_time_limit": "none", "precision": "fp32"}
        model = YOLO(root / "ckpt/yolo/yolov8x.pt")

        def yolo(images: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
            found = model.predict(
                images,
                imgsz=size,
                conf=floor,
                iou=0.7,
                classes=[0],
                device=0,
                verbose=False,
            )
            return [
                (item.boxes.xyxy.cpu().numpy(), item.boxes.conf.cpu().numpy())
                for item in found
            ]

        return yolo, settings
    if name == "rfdetr-l":
        rfdetr = RFDetrPersonDetector(
            root / "ckpt/rfdetr/rf-detr-large-2026.pth",
            device="cuda",
            confidence=floor,
            precision="fp16" if engines else "fp32",
            engines=(EngineBundle.read(root / "ckpt/tensorrt/rfdetr-l/704x704/b1"),) if engines else (),
        )
        settings = {"input": "704x704", "precision": "trt-fp16" if engines else "fp32"}
        detector: RFDetrPersonDetector | DinoPersonDetector = rfdetr
    elif name == "dino-swinl":
        detector = DinoPersonDetector(
            root / "ckpt/dino/checkpoint0029_4scale_swin.pth",
            root / "third_party/DINO",
            device="cuda",
            confidence=floor,
            short_side=800,
            max_long_side=1333,
            engines=(EngineBundle.read((engines / name).resolve()),) if engines else (),
        )
        settings = {"input": "short 800 / long 1333", "precision": "trt-fp16 (backbone), fp32" if engines else "fp32"}
    else:
        raise ValueError(name)

    def on_gpu(image: np.ndarray) -> DinoPreparedFrame:
        """DINO の preprocess_frame と同じ計算を GPU で行う（CPU では縮小が推論より遅いため）。"""
        pixels = torch.from_numpy(image).cuda().flip(-1).permute(2, 0, 1).float().div_(255.0)
        height, width = image.shape[:2]
        shape = dino_resized_shape(height, width, short_side=800, max_long_side=1333)
        pixels = functional.resize(pixels, list(shape), antialias=True)
        return DinoPreparedFrame(functional.normalize(pixels, mean=list(DINO_IMAGE_MEAN), std=list(DINO_IMAGE_STD)), (height, width))

    def detect(images: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        if engines and isinstance(detector, DinoPersonDetector):
            detector.load()
            pairs = [images[first : first + 2] for first in range(0, len(images), 2)]
            found = [item for pair in pairs for item in detector.predict_prepared_batch([on_gpu(image) for image in pair])]
            return [(item.boxes_xyxy, item.scores) for item in found]
        requests = [PersonDetectionRequest(image) for image in images]
        results = detector.predict_batch(requests, batch_size=1 if engines else len(requests))
        return [(item.boxes_xyxy, item.scores) for item in results]

    return detect, settings


def batches(
    path: Path, every: int, size: int
) -> Iterator[tuple[list[int], list[np.ndarray]]]:
    capture = cv2.VideoCapture(str(path))
    indices: list[int] = []
    images: list[np.ndarray] = []
    index = 0
    while capture.grab():
        if index % every == 0:
            ok, frame = capture.retrieve()
            if not ok:
                raise ValueError(f"cannot decode {path} frame {index}")
            indices.append(index)
            images.append(frame)
            if len(images) == size:
                yield indices, images
                indices, images = [], []
        index += 1
    if images:
        yield indices, images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help="yolov8x-640 | yolov8x-1280 | rfdetr-l | dino-swinl",
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--videos", type=Path, help="検証セットの一覧。指定すると data は matches のフォルダ")
    parser.add_argument(
        "--root", type=Path, required=True, help="ckpt と third_party がある repo root"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--floor", type=float, default=0.05, help="保存する最低スコア")
    parser.add_argument("--limit", type=int, help="先頭の映像数（動作確認用）")
    parser.add_argument("--engines", type=Path, help="TensorRT エンジンの親フォルダ（engines.py）")
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.9)
    detect, settings = build(args.model, args.root, args.floor, args.engines)
    target = args.output / f"{args.model}_every{args.every}{'_trt16' if args.engines else ''}"
    target.mkdir(parents=True, exist_ok=True)
    seconds, total = 0.0, 0
    videos = listed_videos(args.data, args.videos) if args.videos else meiji_videos(args.data)
    for key, path in videos[: args.limit]:
        if args.videos and (target / f"{key}.npz").exists():  # 中断したときは、保存済みの映像を飛ばして続ける
            print(f"{key} already predicted", flush=True)
            continue
        frames: list[int] = []
        found: list[tuple[np.ndarray, np.ndarray]] = []
        with prefetched(batches(path, args.every, args.batch)) as loaded:
            for indices, images in loaded:
                tick = time.time()
                found.extend(detect(images))
                seconds += time.time() - tick
                frames.extend(indices)
        total += len(frames)
        np.savez_compressed(
            target / f"{key}.part.npz",
            frames=np.array(frames),
            offsets=np.cumsum([0] + [len(scores) for _, scores in found]),
            boxes=np.concatenate([boxes for boxes, _ in found]).astype(np.float32),
            scores=np.concatenate([scores for _, scores in found]).astype(np.float32),
        )
        (target / f"{key}.part.npz").rename(target / f"{key}.npz")
    record = {
        "model": args.model,
        **settings,
        "floor": args.floor,
        "every": args.every,
        "frames": total,
        "inference_seconds": seconds,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    (target / "run.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()

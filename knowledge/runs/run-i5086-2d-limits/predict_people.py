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
from predict_ball import meiji_videos

from src.submodules.models.dino.person_detector import (
    DinoPersonDetector,
    PersonDetectionRequest,
)
from src.submodules.models.rfdetr.person_detector import RFDetrPersonDetector
from src.utils.video.prefetch import prefetched

Detector = Callable[[list[np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]


def build(name: str, root: Path, floor: float) -> tuple[Detector, dict[str, object]]:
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
            root / "ckpt/rfdetr/rf-detr-large-2026.pth", device="cuda", confidence=floor
        )
        settings = {"input": "704x704", "precision": "fp32"}
        detector: RFDetrPersonDetector | DinoPersonDetector = rfdetr
    elif name == "dino-swinl":
        detector = DinoPersonDetector(
            root / "ckpt/dino/checkpoint0029_4scale_swin.pth",
            root / "third_party/DINO",
            device="cuda",
            confidence=floor,
            short_side=800,
            max_long_side=1333,
        )
        settings = {"input": "short 800 / long 1333", "precision": "fp32"}
    else:
        raise ValueError(name)

    def detect(images: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        requests = [PersonDetectionRequest(image) for image in images]
        results = detector.predict_batch(requests, batch_size=len(requests))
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
    parser.add_argument(
        "--root", type=Path, required=True, help="ckpt と third_party がある repo root"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--floor", type=float, default=0.05, help="保存する最低スコア")
    parser.add_argument("--limit", type=int, help="先頭の映像数（動作確認用）")
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.9)
    detect, settings = build(args.model, args.root, args.floor)
    target = args.output / f"{args.model}_every{args.every}"
    target.mkdir(parents=True, exist_ok=True)
    seconds, total = 0.0, 0
    for key, path in meiji_videos(args.data)[: args.limit]:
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
            target / f"{key}.npz",
            frames=np.array(frames),
            offsets=np.cumsum([0] + [len(scores) for _, scores in found]),
            boxes=np.concatenate([boxes for boxes, _ in found]).astype(np.float32),
            scores=np.concatenate([scores for _, scores in found]).astype(np.float32),
        )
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

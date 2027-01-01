"""追跡の比較に使う、検出 1 つずつの姿勢（ViTPose-H）と見た目の特徴（CLIP-ReID）を TensorRT FP16 で取り出す。

入力は DINO（COCO、全画面）の検出のうち score 0.30 以上。追跡も選手の選別もしない。
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.submodules.configuration import ViTPoseHeadConfig
from src.submodules.models import Pose2DFrameSequenceRequest, ViTPosePose2D
from src.tasks.person_tracking.archive import save_features
from src.tasks.person_tracking.contracts import DetectionFeatures
from src.tasks.person_tracking.features import FeatureConfig, pose_boxes
from src.tasks.player_association.appearance.encoders import (
    ClipReIDEncoder,
    encoder_weights,
)
from src.tasks.player_association.appearance.sampling import crop
from src.utils.models.tensorrt_artifacts import EngineBundle
from src.utils.video.prefetch import prefetched

ENCODER, DIMENSION, FLOOR, CHUNK = "clipreid_vitb16_market1501", 1280, 0.30, 64
HEAD = {"in_channels": 1280, "out_channels": 17, "num_deconv_layers": 2, "num_deconv_filters": (256, 256), "num_deconv_kernels": (4, 4),
        "final_conv_kernel": 1, "num_conv_layers": 0, "num_conv_kernels": ()}  # fmt: skip


def usable(boxes: np.ndarray, config: FeatureConfig) -> np.ndarray:
    """追跡の特徴抽出（src の iter_appearance_crops）と同じ、画面内に残る枠の条件（1920x1080）。"""
    clipped = np.rint(boxes)
    clipped[:, 0::2] = clipped[:, 0::2].clip(0, 1920)
    clipped[:, 1::2] = clipped[:, 1::2].clip(0, 1080)
    size = clipped[:, 2:] - clipped[:, :2]
    result: np.ndarray = (size[:, 0] > 0) & (size[:, 1] >= config.min_appearance_height_px)
    return result


def chunks(path: Path, frames: int) -> Iterator[list[tuple[int, np.ndarray]]]:
    capture, part = cv2.VideoCapture(str(path)), []
    for index in range(frames):
        ok, image = capture.read()
        if not ok:
            raise ValueError(f"{path}: ended at frame {index}")
        part.append((index, image))
        if len(part) == CHUNK or index == frames - 1:
            yield part
            part = []


class Extractor:
    """検出の枠を受け取り、1 映像分の姿勢と見た目の特徴を返す。"""

    def __init__(self, root: Path, pose_engine: Path) -> None:
        self.config = FeatureConfig(min_appearance_height_px=1.0)
        self.pose = ViTPosePose2D(root / "ckpt/vitpose/vitpose-h-multi-coco.pth", device="cuda", flip_test=True, batch_size=4, head_config=ViTPoseHeadConfig(**HEAD),
                                  precision="fp16", show_progress=False, engine=EngineBundle.read(pose_engine))  # fmt: skip
        weights = encoder_weights(ENCODER, checkpoint_root=root / "ckpt", external_root=root / "third_party")
        self.encoder = ClipReIDEncoder(ENCODER, weights, "cuda", engine=EngineBundle.read(root / "ckpt/tensorrt/clip/256x128/b1-16"))
        self.threads = ThreadPoolExecutor(4)

    def part(self, images: list[tuple[int, np.ndarray]], rows: list[np.ndarray], boxes: list[np.ndarray], scores: list[np.ndarray]) -> list[DetectionFeatures]:
        owner = np.repeat([index for index, _ in images], [len(row) for row in rows])
        joined = np.concatenate(boxes)
        poses = np.zeros((0, 17, 3), np.float32)
        if len(joined):
            request = Pose2DFrameSequenceRequest(images, pose_boxes(joined, self.config), torch.from_numpy(owner.astype(np.int64)))
            poses = self.pose.predict(request).keypoints.cpu().numpy().astype(np.float32)
        valid, lookup = usable(joined, self.config), dict(images)
        crops = list(self.threads.map(lambda k: crop(lookup[int(owner[k])], joined[k], self.encoder.input_size), np.flatnonzero(valid)))
        embeddings = np.zeros((len(joined), DIMENSION), np.float32)
        embedded = [self.encoder.embed(torch.from_numpy(np.stack(crops[k : k + 16]))).cpu().numpy() for k in range(0, len(crops), 16)]
        if embedded:
            embeddings[valid] = np.concatenate(embedded)
        found, first = [], 0
        for (index, _), row, box, score in zip(images, rows, boxes, scores, strict=True):
            span = slice(first, first + len(row))
            found.append(DetectionFeatures(index, row.astype(np.int64), box, score, poses[span], embeddings[span], valid[span]))
            first = span.stop
        return found

    def video(self, path: Path, rows: list[np.ndarray], boxes: np.ndarray, scores: np.ndarray) -> list[DetectionFeatures]:
        """rows はコマごとの、使う検出の行番号。boxes と scores は全検出。"""
        found: list[DetectionFeatures] = []
        with prefetched(chunks(path, len(rows)), depth=2) as parts:
            for images in parts:
                here = [rows[index] for index, _ in images]
                found += self.part(images, here, [boxes[row] for row in here], [scores[row] for row in here])
        return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=Path(__file__).with_name("validation_set.json"))
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True, help="predict_people.py の出力（dino-swinl_every1_…）")
    parser.add_argument("--root", type=Path, required=True, help="ckpt と third_party がある repo root")
    parser.add_argument("--pose-engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-minutes", type=float, default=0.0, help="検出と並行して動かすとき、次の映像の検出を待つ上限")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    extractor = Extractor(args.root, args.pose_engine)
    names = [(row["clip"], camera, row["num_frames"]) for row in json.loads(args.videos.read_text())["clips"] for camera in row["cameras"]]
    args.output.mkdir(parents=True, exist_ok=True)
    for clip, camera, frames in names:
        name = f"{clip.replace('/', '+')}+{camera}"
        target = args.output / f"{name}.npz"
        if target.exists():
            continue
        limit = time.monotonic() + 60 * args.wait_minutes
        while not (args.detections / f"{name}.npz").exists() and time.monotonic() < limit:
            time.sleep(5)
        start = time.perf_counter()
        with np.load(args.detections / f"{name}.npz") as file:
            offsets, boxes, scores = file["offsets"], file["boxes"].astype(np.float32), file["scores"].astype(np.float32)
        if len(offsets) != frames + 1:
            raise ValueError(f"{name}: detections do not cover the clip")
        strong = [np.arange(first, last)[scores[first:last] >= FLOOR] for first, last in zip(offsets, offsets[1:], strict=False)]
        match, short = clip.split("/")
        found = extractor.video(args.matches / match / "clips" / short / "media" / f"{camera}.mp4", strong, boxes, scores)
        partial = target.with_suffix(".part")
        partial.unlink(missing_ok=True)
        save_features(partial, found, {"video": name, "encoder": ENCODER, "pose": "vitpose-h flip", "precision": "trt-fp16", "floor": FLOOR})
        partial.rename(target)
        print(f"{name}: {frames} frames, {sum(map(len, strong))} people, {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()

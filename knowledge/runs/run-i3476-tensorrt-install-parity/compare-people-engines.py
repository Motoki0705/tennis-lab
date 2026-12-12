"""Compare the new engines to the same PyTorch FP32 models on clip_027."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch

from src.submodules.models.dino.person_detector import PersonDetectionRequest
from src.submodules.models.rtmpose.pose2d import prepare_rtmpose_crop
from src.tennis_scene.pipeline.runtime.model_resources import rfdetr_model, rtmpose_model
from src.tennis_scene.scripts.tensorrt import _pipeline
from src.utils.inference_parity import (
    Coco17Output,
    DetectionOutput,
    compare_coco17,
    compare_detections,
)
from src.utils.io import write_json_atomic
from src.utils.video import OpenCVVideoFrameReader

FIXED_FRAMES = (0, 60, 120, 180, 234)


def frames(run_dir: Path):
    expected = json.loads((run_dir / "media-sha256.json").read_text())
    media = run_dir / "data/tennis_multiview/matches/match_001/clips/clip_027/media"
    inputs = {}
    for camera in ("cam0", "cam1", "cam2", "cam3"):
        path = media / f"{camera}.mp4"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected[camera]:
                raise ValueError(f"Changed input video: {path}")
        selected = {packet.index: packet.frame for packet in OpenCVVideoFrameReader(path)
                    if packet.index in FIXED_FRAMES}
        if tuple(selected) != FIXED_FRAMES:
            raise ValueError(f"Missing fixed frame in {path}")
        inputs.update({f"{camera}/{index}": selected[index] for index in FIXED_FRAMES})
    return inputs


def detect(spec, images):
    model = spec.factory()
    try:
        result = model.predict_batch([PersonDetectionRequest(image) for image in images.values()])
        return {name: DetectionOutput(item.boxes_xyxy, item.scores)
                for name, item in zip(images, result, strict=True)}
    finally:
        spec.release(model)


def pose(spec, crops, batch):
    predictions = []
    model = spec.factory()
    try:
        for start in range(0, len(crops), batch):
            pixels, geometry = zip(*(item for _, item in crops[start:start + batch]), strict=True)
            result = model.predict_crops(torch.from_numpy(np.stack(pixels)), torch.from_numpy(np.stack(geometry)))
            predictions.extend(result.keypoints.numpy())
    finally:
        spec.release(model)
    return {key: Coco17Output(values) for (key, _), values in zip(crops, predictions, strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError(args.receipt)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prepared = frames(args.run_dir)
    pytorch = _pipeline(["people_runtime=pytorch"]).people
    tensorrt = _pipeline([]).people
    pt_rf = rfdetr_model(pytorch)
    trt_rf = rfdetr_model(tensorrt)
    reference = detect(pt_rf, prepared)
    observed = detect(trt_rf, prepared)
    detection = compare_detections(reference, observed)

    crops = []
    boxes = {}
    for name, output in reference.items():
        boxes[name] = np.asarray(output.boxes_xyxy)[:4].tolist()
        for index, box in enumerate(np.asarray(output.boxes_xyxy)[:4]):
            crops.append((f"{name}/{index}", prepare_rtmpose_crop(prepared[name], box)))

    pt_pose = rtmpose_model(pytorch)
    trt_pose = rtmpose_model(tensorrt)
    batch = tensorrt.pose_runtime.batch_size
    pose_comparison = compare_coco17(pose(pt_pose, crops, batch), pose(trt_pose, crops, batch))
    report = {
        "clip": "meiji_4cam/video_000/clip_027",
        "frame_ids": list(prepared),
        "rtmpose_boxes": boxes,
        "rfdetr": asdict(detection),
        "rtmpose": asdict(pose_comparison),
        "plans": {
            "rfdetr": trt_rf.settings["engines"],
            "rtmpose": trt_pose.settings["engines"],
        },
        "pytorch_version": torch.__version__,
        "opencv_version": cv2.__version__,
    }
    write_json_atomic(args.receipt, report)
    print(json.dumps(report, indent=2), flush=True)
    if not (detection.passed and pose_comparison.passed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

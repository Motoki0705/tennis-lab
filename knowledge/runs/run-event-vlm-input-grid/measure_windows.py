"""Measure processor outputs on one synchronized, annotated Meiji event."""

from __future__ import annotations

import argparse
import json
import platform
from hashlib import file_digest, sha256
from importlib.metadata import version
from itertools import product
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch import Tensor

from src.tasks.event_vlm.vlm_inputs import (
    MODEL_SPECS,
    VideoFrames,
    VlmInputs,
    load_inputs,
)
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.video.reader import RandomAccessVideoReader, read_video_timestamps

MEIJI_V4 = Path("data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v4")
MANIFEST_SHA = "8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c"
CLIP, EVENT = "video_000/clip_000", "e001"
SECONDS, FPS, SHORT_EDGES = (1, 2, 4), (2, 4, 8, 15), (None, 448, 720)
LAYOUTS = {
    "cam0": (0,),
    "cam0_cam1": (0, 1),
    "four_videos": (0, 1, 2, 3),
    "tile_2x2": (0, 1, 2, 3),
}
PROMPT = "Classify the tennis event at the middle of the window."


def file_sha(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def json_bytes(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()


def read_event(root: Path) -> tuple[dict[str, Any], list[Path], np.ndarray, float]:
    manifest = read_pinned_json(root / "manifest.json", MANIFEST_SHA)
    clip = next(c for c in manifest["clips"] if c["clip_id"] == CLIP)
    component = clip["ball_events"]["component"]
    relative_event_path = Path(clip["scene"]["path"]).parent / component["path"]
    reviewed = read_pinned_json(root / relative_event_path, component["sha256"])
    if reviewed["output_version"] != 4:
        raise ValueError("Expected a SceneResult v4 event component")
    event = next(
        e for e in reviewed["payload"]["event_evidence"]["events"] if e["id"] == EVENT
    )
    paths = [root / camera["path"] for camera in clip["cameras"]]
    now = []
    size_wh = (1920, 1080)
    fps: float = clip["fps"]
    for camera, path in zip(clip["cameras"], paths, strict=True):
        if file_sha(path) != camera["sha256"] or camera["fps"] != fps:
            raise ValueError(f"Camera digest or FPS mismatch: {camera['camera_id']}")
        now.append(
            read_video_timestamps(path, num_frames=clip["frames"], size_wh=size_wh)
        )
    if [c["camera_id"] for c in clip["cameras"]] != [f"cam{i}" for i in range(4)]:
        raise ValueError("Expected cam0 through cam3 in order")
    if any(not np.array_equal(now[0], other) for other in now[1:]) or not np.allclose(
        now[0], np.arange(clip["frames"]) / fps, rtol=0, atol=1e-7
    ):
        raise ValueError(
            "Camera timestamps are not synchronized on the source time base"
        )
    return (
        {
            "id": manifest["benchmark_id"],
            "manifest_sha256": MANIFEST_SHA,
            "clip_id": CLIP,
            "split": next(
                s
                for s in ("train", "val", "test")
                if CLIP in manifest["splits"][s]["clip_ids"]
            ),
            "event_id": EVENT,
            "event_frame": event["frame"],
            "event_pts_s": float(now[0][event["frame"]]),
            "kind": event["kind"],
            "subtype": event["subtype"],
            "component_path": relative_event_path.as_posix(),
            "component_sha256": component["sha256"],
            "camera_files": clip["cameras"],
            "source_fps": fps,
            "source_size_wh": size_wh,
        },
        paths,
        now[0],
        fps,
    )


def decode(path: Path, indices: tuple[int, ...]) -> np.ndarray:
    out = np.empty((len(indices), 1080, 1920, 3), dtype=np.uint8)
    with RandomAccessVideoReader(path) as reader:
        for i, index in enumerate(indices):
            cv2.cvtColor(reader.read(index), cv2.COLOR_BGR2RGB, dst=out[i])
    return out


def resize(frames: np.ndarray, short: int | None) -> np.ndarray:
    if short is None:
        return frames
    _, height, width, _ = frames.shape
    out = np.empty(
        (len(frames), short, round(width * short / height), 3), dtype=np.uint8
    )
    for frame, target in zip(frames, out, strict=True):
        cv2.resize(
            frame,
            (out.shape[2], out.shape[1]),
            dst=target,
            interpolation=cv2.INTER_AREA,
        )
    return out


def tile(views: list[np.ndarray]) -> np.ndarray:
    frames, h, w, channels = views[0].shape
    canvas = np.empty((frames, 2 * h, 2 * w, channels), dtype=np.uint8)
    for index, view in enumerate(views):
        y, x = divmod(index, 2)
        canvas[:, y * h : (y + 1) * h, x * w : (x + 1) * w] = view
    return canvas


def messages(media: str, count: int) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                *({"type": media} for _ in range(count)),
                {"type": "text", "text": PROMPT},
            ],
        }
    ]


def output_grids(
    inputs: VlmInputs, batch: dict[str, Tensor], videos: list[VideoFrames]
) -> list[list[int]]:
    if not inputs.spec.onevision_video:
        return batch["video_grid_thw"].tolist()
    # OneVision exposes one image grid per frame, in stream and frame order.
    grids = batch["image_grid_thw"].tolist()
    groups = []
    offset = 0
    for video in videos:
        frames = len(video.frames)
        row = grids[offset]
        if row[0] != 1 or grids[offset : offset + frames] != [row] * frames:
            raise ValueError("OneVision returned an unexpected group of frame grids")
        groups.append([frames, *row[1:]])
        offset += frames
    if offset != len(grids):
        raise ValueError("OneVision grid length differs from the supplied frame count")
    return groups


def measure_videos(inputs: VlmInputs, videos: list[VideoFrames]) -> dict[str, Any]:
    try:
        batch = inputs.encode_chat(messages("video", len(videos)), videos=videos)
    except (ValueError, TypeError) as exc:
        return {"status": "rejected", "reason": f"{type(exc).__name__}: {exc}"}
    counts = inputs.count_tokens(batch)
    grids = output_grids(inputs, batch, videos)
    if len(grids) != len(videos):
        raise ValueError("Expected one output grid per video")
    patch_processor = (
        inputs.processor.image_processor
        if inputs.spec.onevision_video
        else inputs.processor.video_processor
    )
    tp, patch = patch_processor.temporal_patch_size, patch_processor.patch_size
    return {
        "status": "ok",
        "visual_tokens": counts.visual_tokens,
        "total_tokens": counts.total_tokens,
        "processed_t_h_w": [[t * tp, h * patch, w * patch] for t, h, w in grids],
        "over_context": counts.total_tokens > inputs.context_length,
    }


def measure_conditions(
    models: dict[str, VlmInputs],
    native: list[np.ndarray],
    fps: float,
    indices: tuple[int, ...],
) -> list[dict[str, Any]]:
    conditions = []
    for short_edge in SHORT_EDGES:
        individual = [resize(view, short_edge) for view in native]
        digests = [
            sha256(memoryview(view).cast("B")).hexdigest() for view in individual
        ]
        for layout, selection in LAYOUTS.items():
            streams = [individual[i] for i in selection]
            stream_digests = [digests[i] for i in selection]
            if layout == "tile_2x2":
                streams = [
                    tile(
                        [resize(view, short_edge // 2) for view in native]
                        if short_edge
                        else native
                    )
                ]
                stream_digests = [sha256(memoryview(streams[0]).cast("B")).hexdigest()]
            inputs = [VideoFrames(view, fps, indices) for view in streams]
            shapes = [view.shape for view in streams]
            fingerprint = sha256(
                json_bytes([fps, indices, selection, shapes, stream_digests])
            ).hexdigest()
            conditions.append(
                {
                    "short_edge": short_edge,
                    "layout": layout,
                    "rgb_t_h_w_c": shapes,
                    "window_sha256": fingerprint,
                    "models": {
                        key: measure_videos(model, inputs)
                        for key, model in models.items()
                    },
                }
            )
            del streams, inputs
    return conditions


def model_record(inputs: VlmInputs) -> dict[str, Any]:
    processor = inputs.processor.video_processor
    size = getattr(processor, "size", None)
    return {
        "repo_id": inputs.spec.repo_id,
        "revision": inputs.spec.revision,
        "processor": type(inputs.processor).__name__,
        "context_length": inputs.context_length,
        "chat_eos_id": inputs.tokenizer.eos_token_id,
        "cpt_eos_id": inputs.document_eos_id,
        "bos_id": inputs.tokenizer.bos_token_id,
        "pad_id": inputs.tokenizer.pad_token_id,
        "video_defaults": {
            "size": dict(size) if size is not None else None,
            **{
                name: getattr(processor, name, None)
                for name in (
                    "fps",
                    "target_fps",
                    "min_frames",
                    "max_frames",
                    "min_pixels",
                    "max_pixels",
                    "patch_size",
                    "temporal_patch_size",
                    "cap_pixels_per_frame",
                )
            },
        },
    }


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    benchmark, paths, pts, source_fps = read_event(args.benchmark)
    models = {
        key: load_inputs(key, cache_dir=args.hub, local_files_only=not args.fetch)
        for key in MODEL_SPECS
    }
    environment = {
        name: version(name)
        for name in (
            "transformers",
            "huggingface-hub",
            "tokenizers",
            "jinja2",
            "torch",
            "torchvision",
            "numpy",
            "Pillow",
            "opencv-python",
            "av",
        )
    }
    image_probe = {}
    windows = []
    for seconds, fps in product(SECONDS, FPS):
        start = benchmark["event_pts_s"] - seconds / 2
        if start < pts[0] or start + seconds > pts[-1] + 1 / source_fps:
            raise ValueError(
                "The annotated event does not have the full requested window"
            )
        targets = start + np.arange(seconds * fps) / fps
        indices = tuple(int(np.argmin(np.abs(pts - t))) for t in targets)
        relative_indices = tuple(i - indices[0] for i in indices)
        native = [decode(path, indices) for path in paths]
        if not image_probe:
            images = [Image.fromarray(resize(view[:1], 448)[0]) for view in native[:2]]
            for key, model in models.items():
                batch = model.encode_chat(messages("image", len(images)), images=images)
                counts = model.count_tokens(batch)
                image_probe[key] = {
                    "visual_tokens": counts.visual_tokens,
                    "total_tokens": counts.total_tokens,
                }
            del batch
        conditions = measure_conditions(models, native, source_fps, relative_indices)
        windows.append(
            {
                "seconds": seconds,
                "fps": fps,
                "source_frame_indices": indices,
                "source_pts_s": pts[list(indices)].tolist(),
                "conditions": conditions,
            }
        )
        del native
        rejected = sum(
            result["status"] == "rejected"
            for condition in conditions
            for result in condition["models"].values()
        )
        print(
            f"{seconds}s × {fps}fps: {len(conditions) * len(models)} cases, {rejected} processor rejections",
            flush=True,
        )
        if args.pilot:
            break
    result = {
        "schema_version": 1,
        "benchmark": benchmark,
        "environment": {"python": platform.python_version(), **environment},
        "script_sha256": file_sha(Path(__file__)),
        "models": {key: model_record(model) for key, model in models.items()},
        "layouts": LAYOUTS,
        "prompt": PROMPT,
        "two_images": image_probe,
        "windows": windows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(json_bytes(result) + b"\n")
    print(
        f"{args.output}: {len(windows)} window schedules, SHA-256 {file_sha(args.output)}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=MEIJI_V4)
    parser.add_argument("--hub", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument(
        "--pilot", action="store_true", help="Run the first window schedule only"
    )
    run(parser.parse_args())

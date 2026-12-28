"""Read the pinned single-view inputs. No Match, scene or teacher lookup."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from threading import BoundedSemaphore
from typing import Any, Protocol

import av
import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from src.tasks.event_vlm.vlm_inputs import EVALUATION_MODEL_SPECS, load_inputs
from src.tennis_scene.analytics.ingest.input_files import FileRef

from ..generate_dataset.dataset import load_input
from ..generate_dataset.inputs import IMAGE_SIZE, TIME_BASE, Arrays, resize_rgb

INPUTS = Path("mono_scene_fm/match001-v1/inputs")
MATCH = Path("tennis_multiview/matches/match_001")
INPUT_SHA = "d6f4cc42f615cefcb6f282bc90c4bfb7e504b6cfff7ff9cabfc0b10f85a863ea"
MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"
TRANSFORMERS = "5.27.1"
PAD = 248057
Row = dict[str, Any]
Batch = dict[str, Tensor]


class Inputs(Protocol):
    """What extraction and feature checks need: match videos or Web clips."""

    manifest_sha: str
    rows: list[Row]

    def read(self, row: Row) -> Arrays: ...

    def decode(self, row: Row, table: Arrays) -> NDArray[np.uint8]: ...


class FilmedInputs(Inputs, Protocol):
    """Also the files, for the detectors that read every frame of a video."""

    def video(self, row: Row) -> FileRef: ...


def decode_video(
    path: Path, row: Row, table: Arrays, threads: int = 1
) -> NDArray[np.uint8]:
    """RGB [frames, 448, 768, 3] at the chosen source frames of a verified video.

    More ``threads`` decode, convert and resize side by side. The pixels are the same:
    H.264 fixes the decoded picture, and each frame is converted on its own.
    """
    if threads > 1:
        return _decode_in_threads(path, row, table, threads)
    frames = np.empty((row["frames"], *IMAGE_SIZE[::-1], 3), dtype=np.uint8)
    chosen, count = 0, 0
    with av.open(str(path)) as container:
        (stream,) = container.streams.video
        if stream.time_base != Fraction(1, TIME_BASE):
            raise ValueError(f"Unexpected time base: {path}")
        for index, frame in enumerate(container.decode(stream)):
            count += 1
            if chosen < len(frames) and index == table["frame"][chosen]:
                if frame.pts != table["pts"][chosen]:
                    raise ValueError(f"PTS mismatch: {path} frame {index}")
                frames[chosen] = resize_rgb(frame.to_ndarray(format="rgb24"))
                chosen += 1
    if count != table["num_frames"] or chosen != len(frames):
        raise ValueError(f"Incomplete video: {path}")
    return frames


def _decode_in_threads(
    path: Path, row: Row, table: Arrays, threads: int
) -> NDArray[np.uint8]:
    frames = np.empty((row["frames"], *IMAGE_SIZE[::-1], 3), dtype=np.uint8)
    chosen, count = 0, 0
    # A full-size picture takes 6 MB, so only a few of them wait at a time.
    room = BoundedSemaphore(2 * threads)

    def place(index: int, frame: av.VideoFrame) -> None:
        try:
            frames[index] = resize_rgb(frame.to_ndarray(format="rgb24"))
        finally:
            room.release()

    jobs: list[Future[None]] = []
    with (
        ThreadPoolExecutor(threads, thread_name_prefix="fm-resize") as pool,
        av.open(str(path)) as container,
    ):
        (stream,) = container.streams.video
        if stream.time_base != Fraction(1, TIME_BASE):
            raise ValueError(f"Unexpected time base: {path}")
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = threads
        for index, frame in enumerate(container.decode(stream)):
            count += 1
            if chosen < len(frames) and index == table["frame"][chosen]:
                if frame.pts != table["pts"][chosen]:
                    raise ValueError(f"PTS mismatch: {path} frame {index}")
                room.acquire()
                jobs.append(pool.submit(place, chosen, frame))
                chosen += 1
        for job in jobs:
            job.result()
    if count != table["num_frames"] or chosen != len(frames):
        raise ValueError(f"Incomplete video: {path}")
    return frames


class VideoInputs:
    manifest_sha = INPUT_SHA

    def __init__(self, data: Path):
        self.data = data.resolve(strict=True)
        self.inputs = self.data / INPUTS
        manifest = FileRef(self.inputs / "manifest.json", INPUT_SHA).read_json()
        self.rows: list[Row] = manifest["examples"]
        self.hashes = manifest["source_sha256"]
        if len(self.rows) != 220 or any(
            r["split"] not in ("train", "val")
            or r["media"] != f"clips/{r['clip']}/media/{r['camera']}.mp4"
            for r in self.rows
        ):
            raise ValueError("Expected only the 220 pinned train/val videos")

    def video(self, row: Row) -> FileRef:
        media = row["media"]
        return FileRef(self.data / MATCH / media, self.hashes[media])

    def read(self, row: Row) -> Arrays:
        return load_input(self.inputs, row)

    def verify(self) -> None:
        for row in self.rows:
            self.read(row)
            self.video(row).verify()

    def decode(self, row: Row, table: Arrays) -> NDArray[np.uint8]:
        return decode_video(self.video(row).verify(), row, table)


def processor_from_cache(cache: Path) -> Any:
    import transformers

    spec = EVALUATION_MODEL_SPECS["M5"]
    if (spec.repo_id, spec.revision, transformers.__version__) != (
        MODEL,
        REVISION,
        TRANSFORMERS,
    ):
        raise ValueError("Expected pinned Qwen4 and Transformers 5.27.1")
    processor = load_inputs("M5", cache_dir=cache, local_files_only=True).processor
    if (
        "cap_pixels_per_frame"
        not in processor.video_processor.valid_kwargs.__annotations__
    ):
        raise ValueError("Missing Qwen4 video processor options")
    return processor


def encode(processor: Any, rgb: NDArray[np.uint8]) -> Batch:
    n = len(rgb)
    if n == 0 or rgb.shape != (n, *IMAGE_SIZE[::-1], 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected nonempty uint8 [F,448,768,3]")
    chat = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "video"}]}],
        tokenize=True,
        enable_thinking=False,
        add_generation_prompt=False,
    )
    raw = processor(
        input_ids=chat,
        videos=[rgb],
        video_metadata=[
            dict(fps=30, total_num_frames=n, frames_indices=list(range(n)))
        ],
        do_sample_frames=False,
        do_resize=False,
        cap_pixels_per_frame=False,
        return_tensors="pt",
    )
    raw.pop("video_metadata", None)
    t = (n + 1) // 2
    if raw["video_grid_thw"].tolist() != [[t, 28, 48]] or raw[
        "pixel_values_videos"
    ].shape != (t * 1344, 1536):
        raise ValueError("Unexpected Qwen4 video grid or patch count")

    # Keep both sets of delimiters (the chat wrapper and each timestamped grid).
    # Round after averaging the two float seconds, as in processing_qwen4.py.
    if len(chat) != 21 or chat[16:] != [248053, PAD, 248054, 248046, 198]:
        raise ValueError("Unexpected video-only template")
    expected = chat[:17]
    for i in range(0, n, 2):
        center = (i / 30 + min(i + 1, n - 1) / 30) / 2
        expected.extend(
            processor.tokenizer.tokenize_segment(
                f"<{center:.1f} seconds>", allow_special=False
            )
        )
        expected.extend([248053, *([PAD] * 336), 248054])
    expected.extend(chat[18:])
    ids = raw["input_ids"]
    mask = ids == PAD
    if (
        ids.tolist() != [expected]
        or len(expected) > 1_048_576
        or mask.sum() != 336 * t
        or not torch.equal(raw["mm_token_type_ids"], mask.long() * 2)
        or not torch.equal(raw["attention_mask"], torch.ones_like(ids))
    ):
        raise ValueError("Timestamp, length or video token mismatch")
    return dict(raw)


def token_info(batch: Batch) -> Row:
    ids = batch["input_ids"]
    return dict(
        video_grid_thw=batch["video_grid_thw"].tolist(),
        video_tokens=int((ids == PAD).sum()),
        tokens=ids.shape[1],
        input_ids_sha256=sha256(
            ids.numpy().astype("<i8", copy=False).tobytes()
        ).hexdigest(),
    )

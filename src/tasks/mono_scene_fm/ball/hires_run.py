"""E020 detector. Resume a verified prefix per video and method, without labels."""

import argparse
import json
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch

from src.tasks.ball_detection.checkpoints.heatmap import load_ball_checkpoint
from src.tasks.ball_detection.inference import BallDetectionPredictor
from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.video import OpenCVVideoFrameReader

from ..features.inputs import INPUT_SHA, Row, VideoInputs
from ..generate_dataset.inputs import SOURCE_SIZE, Arrays
from . import hires
from .hires import DEFAULTS, WINDOW, Peaks, detect, highest, owners, path, points
from .hires_seed import SEED_SHA
from .store import CHECKPOINT

BLOCK = 128
VERSION = "e020-v1"
METHODS = (*DEFAULTS, "b512")


def load_model(checkpoint: Path, device: str) -> BallDetectionPredictor:
    loaded = load_ball_checkpoint(FileRef(checkpoint, CHECKPOINT).verify())
    model = BallDetectionPredictor(
        loaded.model_io,
        torch.device(device),
        subpixel_refine=True,
        image_normalization=loaded.image_normalization,
    )
    spec = model.adapter.spec
    if (
        model.configured_frames,
        spec.in_channels,
        spec.model_name,
        loaded.image_normalization.enabled,
    ) != (WINDOW, 2, "conv_next_unet", True):
        raise ValueError("Expected E012 detector")
    return model


def seed_peaks(seed: np.lib.npyio.NpzFile, row: Row) -> Peaks:
    peaks = Peaks(*(seed[row["file"] + "/" + k] for k in ("uv_px", "scores", "valid")))
    peaks.check(row["num_frames"])
    return peaks


def identity(method: str, video: FileRef, row: Row) -> dict[str, str]:
    # Cover geometry, DP and preprocessing, including all numerical constants.
    config = dict(
        version=VERSION,
        method=method,
        block=BLOCK,
        code=[file_sha256(Path(f)) for f in (hires.__file__, __file__)],
    )
    digest = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return dict(
        method=method,
        video_sha256=video.sha256,
        checkpoint_sha256=CHECKPOINT,
        config_sha256=digest,
        inputs_sha256=INPUT_SHA,
        seed_sha256=SEED_SHA,
        input_sha256=row["sha256"],
    )


def checksum(data: Arrays) -> str:
    h = sha256()
    for key in sorted(data):
        a = data[key]
        h.update(str((key, a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save(dest: Path, meta: dict[str, str], peaks: Peaks, final: bool) -> None:
    data: Arrays = {k: np.asarray(v) for k, v in meta.items()}
    data.update(
        uv_px=peaks.uv,
        scores=peaks.score,
        valid=peaks.valid,
        frame=np.arange(len(peaks.score), dtype=np.int32),
    )
    if final:
        data.update(dp=points(peaks, path(peaks)), top=highest(peaks))
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = dest.with_suffix(".tmp")
    with pending.open("wb") as f:
        np.savez(f, **data, sha256=checksum(data))
    pending.replace(dest)


def read(dest: Path, meta: dict[str, str], n: int) -> tuple[Peaks, Arrays]:
    with np.load(dest, allow_pickle=False) as z:
        data = dict(z)
    if data.pop("sha256").item() != checksum(data) or any(
        data[k].item() != v for k, v in meta.items()
    ):
        raise ValueError(f"E020 hash mismatch: {dest}")
    peaks = Peaks(data["uv_px"], data["scores"], data["valid"])
    m = len(peaks.score)
    peaks.check(m)
    if (
        not 0 < m <= n
        or (m < n and m % BLOCK)
        or not np.array_equal(data["frame"], np.arange(m))
        or any((k in data) != (m == n) for k in ("dp", "top"))
    ):
        raise ValueError(f"Invalid E020 prefix: {dest}")
    return peaks, data


def blocks(
    video: Path, owner: np.ndarray, start: int
) -> Iterator[tuple[int, int, dict[int, np.ndarray]]]:
    # Keep boundary context. Decode sequentially, including on a partial restart.
    frames: dict[int, np.ndarray] = {}
    packets = iter(OpenCVVideoFrameReader(video))
    index = 0
    try:
        for first in range(start, len(owner), BLOCK):
            stop = min(first + BLOCK, len(owner))
            lo = owner[first]
            frames = {k: v for k, v in frames.items() if k >= lo}
            while index < owner[stop - 1] + WINDOW:
                packet = next(packets, None)
                if (
                    packet is None
                    or packet.index != index
                    or packet.original_size != SOURCE_SIZE
                ):
                    raise ValueError(f"Invalid video at {video} frame {index}")
                if index >= lo:
                    frames[index] = packet.frame
                index += 1
            if stop == len(owner) and next(packets, None) is not None:
                raise ValueError(f"Unexpected extra frames: {video}")
            yield first, stop, frames
    finally:
        packets.close()


def run_view(
    model: BallDetectionPredictor,
    video: FileRef,
    row: Row,
    seed: Peaks,
    methods: list[str],
    output: Path,
    prior_output: Path | None = None,
) -> None:
    n = row["num_frames"]
    media = video.verify()
    state = {}
    for method in methods:
        dest = output / method / row["file"]
        meta = identity(method, video, row)
        peaks = Peaks.empty(n)
        done = 0
        saved = dest
        if not dest.exists() and prior_output is not None:
            saved = prior_output / method / row["file"]
        if saved.exists():
            prior, _ = read(saved, meta, n)
            done = len(prior.score)
            if done == n:
                if saved != dest:
                    save(dest, meta, prior, True)
                continue
            for dst, src in zip(peaks, prior, strict=True):
                dst[:done] = src
        state[method] = (done, peaks, dest, meta)
    if not state:
        return
    track = points(seed, path(seed))
    owner = owners(n)
    start = min(v[0] for v in state.values())
    for first, stop, frames in blocks(media, owner, start):
        for method, (done, peaks, dest, meta) in state.items():
            if first < done:
                continue
            part = detect(model, method, frames, track, owner[first:stop], first)
            for dst, src in zip(peaks, part, strict=True):
                dst[first:stop] = src
            save(dest, meta, Peaks(*(a[:stop] for a in peaks)), stop == n)
        print(row["file"], stop, n, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("ckpt/ball_detection/i935-mixed-ft-s42-epoch09.ckpt"),
    )
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prior-output", type=Path)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(DEFAULTS))
    args = parser.parse_args()
    if args.split == "train" and len(args.methods) != 1:
        parser.error("Train requires one selected method")
    if args.prior_output is not None and not args.prior_output.is_dir():
        parser.error("Missing previous attempt")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    source = VideoInputs(args.data)
    with np.load(FileRef(args.seed, SEED_SHA).verify(), allow_pickle=False) as seed:
        model = load_model(args.checkpoint, "cuda")
        for row in source.rows:
            if row["split"] == args.split:
                run_view(
                    model,
                    source.video(row),
                    row,
                    seed_peaks(seed, row),
                    args.methods,
                    args.output,
                    args.prior_output,
                )


if __name__ == "__main__":
    main()

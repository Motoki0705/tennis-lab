"""E020 single-camera selection and T8 crops in original presentation order."""

from typing import NamedTuple

import numpy as np
import torch

from src.tasks.ball_detection.inference import BallDetectionPredictor
from src.tasks.ball_detection.model_io.contracts import BallCandidateConfig
from src.utils.geometry.keypoints import denormalize_grid_keypoints
from src.utils.video import BgrToTensorTransform
from src.utils.video.windows import build_window_starts, chunked

from ..generate_dataset.inputs import SOURCE_SIZE, resize_pixels

DEFAULTS = ("a512", "a768", "a1024", "b1024")
WIDTHS = dict(a512=512, a768=768, a1024=1024, b1024=1024, b512=512, full=1920)
WINDOW = 8
STRIDE = 4
BATCH = 4
CANDIDATES = BallCandidateConfig(max_candidates=8, nms_kernel=5, patch_size=5)
K = CANDIDATES.max_candidates
TRANSFORM = BgrToTensorTransform(image_size=(288, 512))


class Peaks(NamedTuple):
    uv: np.ndarray
    score: np.ndarray
    valid: np.ndarray

    @classmethod
    def empty(cls, n: int) -> "Peaks":
        return cls(
            np.zeros((n, K, 2), np.float32),
            np.zeros((n, K), np.float32),
            np.zeros((n, K), bool),
        )

    def check(self, n: int) -> None:
        if (
            self.uv.shape != (n, K, 2)
            or self.score.shape != (n, K)
            or self.valid.shape != (n, K)
            or self.uv.dtype != np.float32
            or self.score.dtype != np.float32
            or self.valid.dtype != bool
            or not np.isfinite(self.uv).all()
            or not np.isfinite(self.score).all()
            or (self.uv < 0).any()
            or (self.uv > np.subtract(SOURCE_SIZE, 1)).any()
            or (self.score < 0).any()
            or (self.score > 1).any()
            or np.any(self.valid[:, 1:] & ~self.valid[:, :-1])
            or np.any(self.score[:, 1:] > self.score[:, :-1])
            or self.uv[~self.valid].any()
            or self.score[~self.valid].any()
        ):
            raise ValueError("Invalid E020 peaks")


def path(peaks: Peaks) -> np.ndarray:
    """Fixed 2D-only Viterbi. Each index is a peak or -1 for missing."""
    n = len(peaks.score)
    peaks.check(n)
    xy = resize_pixels(peaks.uv)
    reward = np.log(np.maximum(peaks.score.astype(float), 1e-4) / 0.1)
    reward[~peaks.valid] = -np.inf
    values = np.empty_like(reward)
    parent = np.full((n, K), -1, np.int64)
    best, end = 0.0, -1
    for t in range(n):
        # Restart from the best prefix at cost 3, or start a new path.
        prev = np.full(K, max(0.0, best - 3.0))
        if best > 3:
            parent[t] = end
        if t:
            lo = max(0, t - 12)
            gap: np.ndarray = (t - np.arange(lo, t))[:, None, None]
            d2 = ((xy[lo:t, :, None] - xy[t]) ** 2).sum(-1)
            link = values[lo:t, :, None] - np.log1p(d2 / gap / 12**2) - 0.15 * (gap - 1)
            matrix = link.reshape(-1, K)
            index = matrix.argmax(0)
            linked = matrix[index, np.arange(K)]
            take = linked > prev
            prev[take] = linked[take]
            parent[t, take] = lo * K + index[take]
        values[t] = reward[t] + prev
        k = values[t].argmax()
        if values[t, k] > best:
            best, end = values[t, k], t * K + int(k)
    result: np.ndarray = np.full(n, -1, np.int64)
    while end >= 0:
        t, k = divmod(end, K)
        result[t] = k
        end = int(parent[t, k])
    return result


def points(peaks: Peaks, indices: np.ndarray) -> np.ndarray:
    """Source pixels, score and presence. Never interpolate a gap."""
    out: np.ndarray = np.zeros((len(indices), 4), np.float32)
    t = np.flatnonzero(indices >= 0)
    k = indices[t]
    out[t, :2] = peaks.uv[t, k]
    out[t, 2] = peaks.score[t, k]
    out[t, 3] = 1
    return out


def highest(peaks: Peaks) -> np.ndarray:
    index = np.where(peaks.valid, peaks.score, -1).argmax(1)
    return points(peaks, np.where(peaks.valid.any(1), index, -1))


def owners(n: int) -> np.ndarray:
    starts = build_window_starts(frame_count=n, sequence_length=WINDOW, stride=STRIDE)
    # Split at the midpoint between consecutive window centres, ties to the left.
    ends = [
        (a + b + WINDOW - 1) // 2 + 1 for a, b in zip(starts, starts[1:], strict=False)
    ]
    return np.repeat(starts, np.diff([0, *ends, n]))


class Crop(NamedTuple):
    x: int
    y: int
    width: int
    height: int

    def source(self, coords: np.ndarray) -> np.ndarray:
        xy: np.ndarray = denormalize_grid_keypoints(
            coords, self.width, self.height
        ) + np.array([self.x, self.y], np.float32)
        return xy

    def tensor(self, frame: np.ndarray) -> torch.Tensor:
        return TRANSFORM(
            frame[self.y : self.y + self.height, self.x : self.x + self.width]
        )


def crops(method: str, track: np.ndarray) -> list[Crop]:
    w = WIDTHS[method]
    h = w * 9 // 16
    width, height = SOURCE_SIZE
    if method.startswith("a"):
        xy = track[track[:, 3] > 0, :2]
        if not len(xy):
            return []
        origin = np.median(xy, axis=0) - np.array([w - 1, h - 1]) / 2
        x, y = np.clip(np.rint(origin), 0, [width - w, height - h]).astype(int)
        return [Crop(int(x), int(y), w, h)]
    xs = np.linspace(0, width - w, (width + w - 1) // w).round().astype(int)
    ys = np.linspace(0, height - h, (height + h - 1) // h).round().astype(int)
    return [Crop(int(x), int(y), w, h) for y in ys for x in xs]


def merge(tiles: list[Peaks], cell_wh: np.ndarray) -> Peaks:
    """Cross-tile NMS in native heatmap cells. Keep each tile's original NMS."""
    if len(tiles) == 1:
        return tiles[0]
    uv, score, valid = (
        np.concatenate(parts, axis=1) for parts in zip(*tiles, strict=True)
    )
    radius = cell_wh * (CANDIDATES.nms_kernel // 2)
    result = Peaks.empty(len(score))
    for t, order in enumerate(np.argsort(-score, axis=1, kind="stable")):
        kept: list[int] = []
        for j in order:
            if not valid[t, j]:
                continue
            if any(
                j // K != i // K and np.all(np.abs(uv[t, i] - uv[t, j]) <= radius)
                for i in kept
            ):
                continue
            kept.append(j)
            if len(kept) == K:
                break
        for dst, src in zip(result, (uv, score, valid), strict=True):
            dst[t, : len(kept)] = src[t, kept]
    return result


def detect(
    model: BallDetectionPredictor,
    method: str,
    frames: dict[int, np.ndarray],
    track: np.ndarray,
    owner: np.ndarray,
    first: int,
) -> Peaks:
    """Process exactly the owners of this block, including windows crossing 128."""
    out = Peaks.empty(len(owner))
    jobs: list[tuple[int, Crop, int]] = []
    for start in np.unique(owner):
        boxes = crops(method, track[start : start + WINDOW])
        jobs.extend((int(start), box, len(boxes)) for box in boxes)
    tiles: list[Peaks] = []
    for batch in chunked(jobs, BATCH):
        images = torch.stack(
            [
                torch.stack([box.tensor(frames[i]) for i in range(s, s + WINDOW)])
                for s, box, _ in batch
            ]
        )
        pred = model.predict(images, candidate_config=CANDIDATES)
        c = pred.candidates
        for b, (s, box, count) in enumerate(batch):
            take = np.flatnonzero(owner == s)
            local = take + first - s
            valid = c.valid[b].numpy()[local]
            uv = box.source(c.coords[b].numpy()[local])
            uv[~valid] = 0
            tiles.append(Peaks(uv, c.scores[b].numpy()[local], valid))
            if len(tiles) == count:
                h, w = pred.heatmaps.shape[-2:]
                cell = np.divide([box.width - 1, box.height - 1], [w - 1, h - 1])
                for dst, src in zip(out, merge(tiles, cell), strict=True):
                    dst[take] = src
                tiles.clear()
    out.check(len(owner))
    return out

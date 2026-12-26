"""E005: fit balanced patch ridge probes and evaluate detections in input pixels."""

from __future__ import annotations

from hashlib import sha256

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from ..features.inputs import Row
from ..training.data import Dataset, Example

SIZE = np.array([768, 448])
TRAIN_STEP, VAL_STEP = 24, 12


def targets(e: Example, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Use the same 30 Hz indices, visibility and subpixel locations for every grid."""

    def project(xyz: np.ndarray, mask: np.ndarray) -> np.ndarray:
        xy, front = e.camera().project(xyz[::step])
        valid = (
            mask[::step].astype(bool)
            & front
            & ((xy >= -0.5) & (xy < SIZE - 0.5)).all(-1)
        )
        result: np.ndarray = np.where(valid[..., None], xy, np.nan)
        return result

    return (
        project(e.teacher["player_position"], e.teacher["player_smpl_valid"]),
        project(e.teacher["ball_3d"], e.teacher["ball_weight"])[:, None, :],
    )


def pixels(grid: tuple[int, int]) -> np.ndarray:
    h, w = grid
    y, x = np.indices((h, w))
    result: np.ndarray = (np.stack((x, y), -1).reshape(-1, 2) + 0.5) * (
        SIZE / [w, h]
    ) - 0.5
    return result


def cell_ids(xy: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    h, w = grid
    uv = np.floor((xy + 0.5) * [w, h] / SIZE).astype(int)
    ids: np.ndarray = uv[..., 1] * w + uv[..., 0]
    return ids


def errors(scores: np.ndarray, points: np.ndarray, centers: np.ndarray) -> list[float]:
    # Predict a fixed number of peaks before seeing the valid teacher count.
    distances = []
    for score, truth in zip(scores, points, strict=True):
        truth = truth[np.isfinite(truth[:, 0])]
        if not len(truth):
            continue
        row = score.copy()
        candidates = []
        for _ in range(points.shape[1]):
            best = centers[row.argmax()]
            candidates.append(best)
            row[np.square(centers - best).sum(1) < 32**2] = -np.inf
        cost = np.linalg.norm(truth[:, None] - np.asarray(candidates)[None], axis=-1)
        distances.extend(cost[linear_sum_assignment(cost)].tolist())
    return distances


def summarize(values: list[float]) -> Row:
    x = np.array(values)
    return dict(
        points=len(x),
        median_px=float(np.median(x)) if len(x) else None,
        **{
            f"within_{r}px": float((x <= r).mean()) if len(x) else None
            for r in (16, 32, 64)
        },
    )


def probe(data: Dataset, device: torch.device) -> Row:
    if (
        not data.identity.get("probe")
        or len(data.specs) != 1
        or any(e.row["split"] != "train" for e in data.train)
        or any(e.row["split"] != "val" for e in data.val)
    ):
        raise ValueError("Expected a single-stream train/val probe subset")
    spec = data.specs[0]
    digest = sha256()
    for split, step in ((data.train, TRAIN_STEP), (data.val, VAL_STEP)):
        for e in split:
            digest.update(e.name.encode())
            for t in targets(e, step):
                digest.update(t.astype("<f8").tobytes())
    report: Row = dict(
        points_sha256=digest.hexdigest(), native=fit(data, device, average=False)
    )
    if spec.grid == (28, 48):
        report["mean_2x2"] = fit(data, device, average=True)
    return report


def fit(data: Dataset, device: torch.device, *, average: bool) -> Row:
    spec = data.specs[0]
    grid = (14, 24) if average else spec.grid
    centers = pixels(grid)

    def features(e: Example, step: int) -> Tensor:
        if not isinstance(e.features, Tensor):
            raise ValueError("One encoder per probe")
        x = e.features[:: step // spec.frame_stride].to(device, dtype=torch.float32)
        if average:
            x = x.reshape(len(x), 14, 2, 24, 2, -1).mean((2, 4))
        return x.flatten(1, 2)

    scale = features(data.train[0], TRAIN_STEP).flatten(0, 1).std(0).clamp_min(1e-3)

    def design(e: Example, step: int) -> Tensor:
        x = features(e, step) / scale
        return torch.cat([x, torch.ones_like(x[..., :1])], -1)

    d = scale.numel() + 1
    gram = torch.zeros((3, d, d), device=device, dtype=torch.float64)
    sums = gram.new_zeros((2, d))
    counts = [0, 0, 0]
    prior = {f"cam{i}": np.full((2, len(centers)), 0.001) for i in range(4)}
    for e in data.train:
        x = design(e, TRAIN_STEP)
        for j, xy in enumerate(targets(e, TRAIN_STEP)):
            t, s = np.nonzero(np.isfinite(xy[..., 0]))
            ids = cell_ids(xy[t, s], grid)
            hit = x[t, ids].double()
            gram[j] += hit.T @ hit
            sums[j] += hit.sum(0)
            counts[j] += len(hit)
            np.add.at(prior[e.row["camera"]][j], ids, 1)
        bg = x.flatten(0, 1)[::4]
        gram[2] += (bg.T @ bg).double()
        counts[2] += len(bg)
    if not min(counts):
        raise ValueError("No positive patches for a training probe")
    report: Row = {"grid": list(grid)}
    for j, label in enumerate(("pelvis", "ball")):
        a = gram[j] / counts[j] + gram[2] / counts[2]
        a.diagonal().add_(0.001 * a.diagonal().mean())
        weight = torch.linalg.solve(a, sums[j] / counts[j]).float()
        values: dict[str, list[float]] = {k: [] for k in ("feature", "prior", "both")}
        for e in data.val:
            scores = (design(e, VAL_STEP) @ weight).cpu().numpy()
            freq = np.log(prior[e.row["camera"]][j])
            combined = (scores - scores.mean()) / max(
                float(scores.std()), 1e-6
            ) + 0.3 * (freq - freq.mean()) / max(float(freq.std()), 1e-6)
            points = targets(e, VAL_STEP)[j]
            for key, v in zip(
                values,
                (scores, np.broadcast_to(freq, scores.shape), combined),
                strict=True,
            ):
                values[key].extend(errors(v, points, centers))
        report[label] = dict(
            train_hits=counts[j], **{k: summarize(v) for k, v in values.items()}
        )
    return report

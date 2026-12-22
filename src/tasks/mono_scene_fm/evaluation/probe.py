"""E005 pilot. Balanced patch ridge classifiers fitted only on training clips."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from ..features.inputs import Row
from ..training.data import Dataset, Example


def locations(e: Example, stride: int) -> tuple[np.ndarray, np.ndarray]:
    # The first frame of each selected temporal patch, as in the E002 probe.
    k = slice(None, None, 2 * stride)

    def indices(xyz: np.ndarray, mask: np.ndarray) -> np.ndarray:
        xy, front = e.camera().project(xyz[k])
        x, y = np.moveaxis(np.floor((xy + 0.5) / 32), -1, 0)
        ok = mask[k].astype(bool) & front & (x >= 0) & (x < 24) & (y >= 0) & (y < 14)
        result: np.ndarray = np.where(ok, y * 24 + x, -1).astype(int)
        return result

    return (
        indices(e.teacher["player_position"], e.teacher["player_smpl_valid"]),
        indices(e.teacher["ball_3d"], e.teacher["ball_weight"])[:, None],
    )


def ranks(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """AUC with half credit for ties and top four against non-positive patches."""
    t, slot = np.nonzero(labels >= 0)
    index = labels[t, slot]
    negative = np.ones_like(scores, dtype=bool)
    negative[t, index] = False
    diff = scores[t] - scores[t, index, None]
    above = (((diff > 0) + 0.5 * (diff == 0)) * negative[t]).sum(1)
    result: np.ndarray = np.column_stack([1 - above / negative[t].sum(1), above < 4])
    return result


def probe(data: Dataset, stream: int, device: torch.device) -> Row:
    def features(e: Example, stride: int) -> Tensor:
        if not isinstance(e.features, tuple):
            raise ValueError("E005 probe expects paired LM and vision features")
        return (
            e.features[stream][::stride].flatten(1, 2).to(device, dtype=torch.float32)
        )

    scale = features(data.train[0], 12).flatten(0, 1).std(0).clamp_min(1e-3)

    def design(e: Example, stride: int) -> Tensor:
        x = features(e, stride) / scale
        return torch.cat([x, torch.ones_like(x[..., :1])], -1)

    d = scale.numel() + 1
    gram = torch.zeros((3, d, d), device=device, dtype=torch.float64)
    sums = gram.new_zeros((2, d))
    counts = [0, 0, 0]
    prior = {f"cam{i}": np.full((2, 336), 0.001) for i in range(4)}
    for e in data.train:
        x = design(e, 12)
        for j, labels in enumerate(locations(e, 12)):
            t, s = np.nonzero(labels >= 0)
            hit = x[t, labels[t, s]].double()
            gram[j] += hit.T @ hit
            sums[j] += hit.sum(0)
            counts[j] += len(hit)
            np.add.at(prior[e.row["camera"]][j], labels[t, s], 1)
        bg = x.flatten(0, 1)[::4]
        gram[2] += (bg.T @ bg).double()
        counts[2] += len(bg)
    if not min(counts):
        raise ValueError("No positive patches for a training probe")
    report: Row = {}
    for j, label in enumerate(("player", "ball")):
        a = gram[j] / counts[j] + gram[2] / counts[2]
        a.diagonal().add_(0.001 * a.diagonal().mean())
        weight = torch.linalg.solve(a, sums[j] / counts[j]).float()
        results: dict[str, list[np.ndarray]] = {
            k: [] for k in ("feature", "prior", "both")
        }
        for e in data.val:
            x = design(e, 6)
            scores = (x @ weight).cpu().numpy()
            freq = np.log(prior[e.row["camera"]][j])
            combined = (scores - scores.mean()) / max(
                float(scores.std()), 1e-6
            ) + 0.3 * (freq - freq.mean()) / max(float(freq.std()), 1e-6)
            labels = locations(e, 6)[j]
            for key, v in zip(
                results,
                (scores, np.broadcast_to(freq, scores.shape), combined),
                strict=True,
            ):
                results[key].append(ranks(v, labels))
        report[label] = dict(train_hits=counts[j])
        for key, values in results.items():
            v = np.concatenate(values)
            report[label][key] = dict(
                hits=len(v),
                auc=float(v[:, 0].mean()) if len(v) else None,
                top4=float(v[:, 1].mean()) if len(v) else None,
            )
    return report

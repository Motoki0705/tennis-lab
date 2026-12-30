"""The end of the path as every step of a sampler saw it: one file for a view.

The first axis of the arrays of a prediction becomes that of the steps. Position ``i`` is
at ``s = i / K``: the estimate of step ``i + 1``, and for ``i = K`` the scene itself,
where the path has ended. Units, frames of reference and names are those of a prediction.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..models.state import Scene
from ..models.transformer import PlayerSlots


class Seen(NamedTuple):
    s: np.ndarray
    slots: PlayerSlots  # nothing scores the players of an empty one, which are the mean
    scenes: list[Scene]


def save(
    path: Path, estimates: Sequence[Scene], end: Scene, slots: PlayerSlots
) -> None:
    steps = [scene.arrays() for scene in (*estimates, end)]
    s = np.arange(len(steps), dtype=np.float32) / len(estimates)
    arrays = {key: np.stack([step[key] for step in steps]) for key in steps[0]}
    np.savez(path, s=s, slots=np.array(slots), **arrays)


def load(path: Path) -> Seen:
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    s, slots = arrays.pop("s"), tuple(arrays.pop("slots").tolist())
    scenes = [
        Scene.from_arrays({key: x[i] for key, x in arrays.items()})
        for i in range(len(s))
    ]
    return Seen(s, slots, scenes)

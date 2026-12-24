"""Compare two scored checkpoints on Meiji, resampling runs of neighbouring clips.

Neighbouring clips share light and shadows, so their differences are correlated (0.48 for
``near`` minus ``even``) and single clips would give too narrow an interval. The interval
covers the choice of clips only, not training seeds or venues.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from report import errors

MISS_PX = 5.0
BLOCK = 12  # clips; 69 clips make a match


def table(path: Path) -> tuple[list[str], np.ndarray]:
    """Missed and scored points per clip and camera."""
    cells = defaultdict(list)
    for row in json.loads(path.read_text())["sets"]["meiji"]:
        cells[row["clip"], row["camera"]].append(row)
    clips, cameras = (sorted({key[i] for key in cells}) for i in (0, 1))
    counts = np.zeros((len(clips), len(cameras), 2))
    for i, clip in enumerate(clips):
        for j, camera in enumerate(cameras):
            values = errors(cells[clip, camera])
            counts[i, j] = (values > MISS_PX).sum(), len(values)
    return clips, counts


def rate(counts: np.ndarray) -> float:
    total = counts.sum(axis=0)
    return float((total[:, 0] / total[:, 1]).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    (clips, a), (other, b) = table(args.baseline), table(args.candidate)
    if clips != other or not np.array_equal(a[..., 1], b[..., 1]):
        raise ValueError("The two files do not score the same points.")
    rng = np.random.default_rng(0)
    starts = rng.integers(len(clips), size=(4000, -(-len(clips) // BLOCK)))
    runs = (starts[..., None] + np.arange(BLOCK)) % len(clips)
    picks = runs.reshape(len(starts), -1)[:, : len(clips)]
    differences = [100 * (rate(b[p]) - rate(a[p])) for p in picks]
    low, high = np.percentile(differences, [2.5, 97.5])
    print(
        f"{args.baseline.stem} {100 * rate(a):.1f} % -> {args.candidate.stem} "
        f"{100 * rate(b):.1f} %: {100 * (rate(b) - rate(a)):+.1f} points "
        f"[{low:+.1f}, {high:+.1f}] over clips"
    )


if __name__ == "__main__":
    main()

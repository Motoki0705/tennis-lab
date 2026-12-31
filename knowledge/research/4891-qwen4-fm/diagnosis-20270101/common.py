"""Where the saved outputs of condition C are, and how a view of them is read. CPU only."""

from __future__ import annotations

from pathlib import Path

import numpy as np

MAIN = Path("/home/kamimura/projects/tennis-lab/.worktree-outputs")
PAGE = MAIN / "issue-4891-clip-e035/mono_scene_fm/steps-page/real-inputs"
ESTIMATES = {  # LSF 4979 (50,000 updates, two generations of one job) and 4980 (20,000)
    "main": PAGE / "geometry/estimates/steps-16-draw-every-4",
    "geometry": PAGE / "geometry/estimates/steps-16-geometry-only-every-4",
    "halfway": PAGE / "halfway/estimates/steps-16-draw-every-4",
}
EVALUATE = (  # LSF 4976: nine samplers, the last scene only
    MAIN
    / "issue-4891-events/mono_scene_fm/evaluate/e035-selfcorrect/20261229T085339Z-5631/result-files"
)
INPUTS = MAIN / "issue-4891-carry/mono_scene_fm/local/inputs"
FRAMES = MAIN / "issue-4891-selfcorrect/mono_scene_fm/versions/allmatch-frames-768-v1"
EVENTS = MAIN / "issue-4891-events/table/v3/allmatch-events-v1.json"
STEPS = (
    MAIN
    / "issue-4891-selfcorrect/mono_scene_fm/analyze/e035-visual-20261230/steps.json"
)
CKPT = Path("/home/kamimura/projects/tennis-lab/ckpt")
OUT = MAIN / "issue-4891-cd-diagnosis/mono_scene_fm/analyze/cd-diagnosis"
CACHE = OUT / "cache"
SETS = ("match_001", "match_006")
FIRST = "match_006-"  # the 14 added clips of 006; video_002-* are the first 23, whose
# contacts were found in the 3D ball (their times were read again in the video)
K = 16
READ = (5, 9, 13)


def views(part: str | None = None) -> list[Path]:
    found = sorted(CACHE.glob("*.npz"))
    return [p for p in found if part is None or str(np.load(p)["part"]) == part]


def boot(
    values: dict[str, float] | list[float], n: int = 10_000
) -> tuple[float, float, float]:
    """The mean over clips and its 95% interval, clips drawn again."""
    x = np.array(list(values.values()) if isinstance(values, dict) else values, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return (np.nan,) * 3
    rng = np.random.default_rng(42)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), *(float(v) for v in np.percentile(means, [2.5, 97.5]))

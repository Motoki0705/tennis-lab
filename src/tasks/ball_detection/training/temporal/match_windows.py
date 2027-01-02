"""Windows of match_001 taught only where the 30 Hz input table of #4891 has a frame.

The V-JEPA decoder of #4894 sees nothing else, so a detector adapted on these
windows gets the same clips and the same teacher points. Images keep the native
59.94 fps. Test views are never listed, so neither their annotation nor their
video is opened.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.tasks.ball_detection.data.datasets.contracts import inside
from src.tasks.ball_detection.data.selection import (
    DatasetSpec,
    Selection,
    TrainingInputs,
)
from src.tasks.ball_detection.data.windows.all_frames import AllFrameWindowConfig
from src.tasks.ball_detection.data.windows.dataset import FrozenBallWindowDataset
from src.tasks.ball_detection.data.windows.plan import prepare_windows
from src.tasks.ball_detection.data.windows.teacher_frames import TeacherFrames
from src.tasks.ball_detection.evaluation.top_point.cases import (
    MATCH_001,
    RECORDING,
    SOURCE_SIZE,
    Case,
    CaseSplit,
    Pins,
    load_cases,
)

SPLITS: tuple[CaseSplit, ...] = ("train", "val")


def clip_id(case: Case) -> str:
    """The name of a view in the ball dataset."""
    return f"meiji/{RECORDING}/{case.clip}/{case.camera}"


def taught_frames(case: Case) -> NDArray[np.bool_]:
    """Observed points between the first and last pixel centre, as the teacher rule asks."""
    return np.array([
        seen and inside(tuple(xy), SOURCE_SIZE, pixel_centers=True)
        for seen, xy in zip(case.observed, case.xy.tolist(), strict=True)
    ], dtype=np.bool_)


def _checked_counts(manifest: Path, split: CaseSplit, cases: tuple[Case, ...]) -> dict[str, int]:
    """Reopen the plan as training does and compare its teachers with the evaluation cases."""
    dataset = FrozenBallWindowDataset(manifest, split=split)
    outside = 0
    for case in cases:
        taught = taught_frames(case)
        expected: NDArray[np.uint8] = np.zeros(case.num_frames, dtype=np.uint8)
        expected[case.frame[taught]] = 1
        if not np.array_equal(dataset.targets[clip_id(case)].codes, expected):
            raise ValueError(f"{clip_id(case)}: window teachers differ from the evaluation points")
        outside += int((case.observed & ~taught).sum())
    counts = dataset.manifest["summaries"][split]["counts"]
    return dict(
        views=len(cases),
        source_frames=sum(case.num_frames for case in cases),
        table_frames=sum(len(case.frame) for case in cases),
        observed_points=sum(int(case.observed.sum()) for case in cases),
        points_outside_image=outside,
        taught_points=counts["observed"],
        packs=counts["packs"],
    )


def prepare_match_windows(
    dataset: Path, timeline: Path, output: Path, *, config: AllFrameWindowConfig, pins: Pins = MATCH_001
) -> dict[str, dict[str, int]]:
    """Write the T-window plans of every train and val view; return the counts of each split."""
    cases = {split: load_cases(dataset, timeline, split, pins=pins) for split in SPLITS}
    frames = {clip_id(case): case.frame.tolist() for views in cases.values() for case in views}
    root = f"ball_detection/{dataset.name}"
    selection = Selection(
        datasets=[DatasetSpec(name="meiji", root=root, clip_ids=sorted(frames))],
        teacher="observed_only", source_weights=None,
    )
    inputs = TrainingInputs(selection, lambda _: dataset, expected={"meiji": pins.dataset_digest})
    source = dict(table=str(timeline / "manifest.json"), sha256=pins.timeline_sha256)
    prepare_windows(
        inputs, output, configs=[config], teacher_frames=TeacherFrames(source=source, clips=frames)
    )
    manifest = output / f"train_T{config.window_length}.json"
    return {split: _checked_counts(manifest, split, cases[split]) for split in SPLITS}

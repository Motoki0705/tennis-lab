"""What the people stage costs per frame and per box, from the finished trial clip.

Each camera of a stage writes its result when it is done, in order. The time between two
results of one stage is the cost of the later one. The first result of a stage also
loads the model, so it only counts as setup. The projection needs the number of boxes
of the clips that are still to do: those of the detector that has read them already,
scaled by how many more or fewer boxes DINO finds in the trial clip.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.utils.io import load_json, save_json

from ..features.inputs import Row
from .inputs import AllMatchInputs

STAGES = ("person_detection", "person_pose_features", "person_appearance_features")
# Boxes of RF-DETR-L in the stored builds, over every camera and source frame.
KNOWN_BOXES = {"match_002": 477_290, "match_003": 1_180_773, "match_007": 187_246}
KNOWN_TRIAL = {"match_003-clip_020": 14_377}


@dataclass(frozen=True)
class Result:
    stage: str
    frames: int
    boxes: int
    finished: float


def results(store: Path) -> list[Result]:
    found = []
    for name, ref in load_json(store / "scene.json")["artifacts"].items():
        stage = name.split("/")[0]
        path = store / ref["path"]
        payload = load_json(path)["payload"]
        offsets = np.load(path.parent / payload["frame_offsets"]["array"])
        found.append(
            Result(stage, len(offsets) - 1, int(offsets[-1]), path.stat().st_mtime)
        )
    if {r.stage for r in found} != set(STAGES):
        raise ValueError(f"{store}: expected the three stages of the people")
    return sorted(found, key=lambda r: r.finished)


def costs(found: list[Result], started: float) -> dict[str, float]:
    """Seconds per source frame of the detector and per box of the two other models."""
    spent: dict[str, list[float]] = {stage: [] for stage in STAGES}
    units: dict[str, list[int]] = {stage: [] for stage in STAGES}
    before = Result("", 0, 0, started)
    setup = 0.0
    for result in found:
        seconds = result.finished - before.finished
        if result.stage == before.stage:
            spent[result.stage].append(seconds)
            count = result.frames if result.stage == STAGES[0] else result.boxes
            units[result.stage].append(count)
        else:
            setup += seconds
        before = result
    if any(sum(u) == 0 for u in units.values()):
        raise ValueError("Every stage needs at least two cameras in a row")
    detection, pose, appearance = (sum(spent[s]) / sum(units[s]) for s in STAGES)
    return dict(
        detection_s_per_frame=detection,
        pose_s_per_box=pose,
        appearance_s_per_box=appearance,
        first_results_and_loading_s=setup,
    )


def project(
    cost: Mapping[str, float], frames: Mapping[str, int], ratio: float
) -> dict[str, float]:
    """Hours per match. ``ratio`` is boxes of DINO per box of RF-DETR."""
    per_box = cost["pose_s_per_box"] + cost["appearance_s_per_box"]
    return {
        match: (
            frames[match] * cost["detection_s_per_frame"]
            + KNOWN_BOXES[match] * ratio * per_box
        )
        / 3600
        for match in KNOWN_BOXES
    }


def report(store: Path, source: AllMatchInputs, started: float) -> Row:
    found = results(store)
    clip = store.name
    views = [r for r in found if r.stage == STAGES[0]]
    boxes, frames = sum(r.boxes for r in views), sum(r.frames for r in views)
    cost = costs(found, started)
    remaining = {
        match: sum(r["num_frames"] for r in source.rows if r["match"] == match)
        for match in KNOWN_BOXES
    }
    ratio = boxes / KNOWN_TRIAL[clip]
    hours = project(cost, remaining, ratio)
    return dict(
        clip=clip,
        source_frames=frames,
        boxes=boxes,
        boxes_per_rfdetr_box=ratio,
        seconds=found[-1].finished - started,
        seconds_per_frame=(found[-1].finished - started) / frames,
        **cost,
        remaining_source_frames=remaining,
        projected_hours=hours,
        projected_total_hours=sum(hours.values()),
        excluded="loading of the models in each job",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path, help="observations/CLIP of the trial")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--started", type=float, required=True, help="Unix time")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.store, AllMatchInputs(args.inputs), args.started)
    save_json(result, args.output)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

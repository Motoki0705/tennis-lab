"""The adopted 3D labels of all matches, in the player slots of the single-view input.

The input is never corrected with the labels. Instead each view gets one fixed order of
the labels for the whole clip, within the near pair and within the far pair. In doubles
it is the order whose projected joints lie nearer to the 2D input (median). If the times
do not agree on it, the labels keep their order and the view is counted. In singles the
one player of a side goes to the slot that the input occupies.

This matches names with the answer in hand, for training and for scoring alike. The
manifest counts the views that it changed, and those where one person fills two slots.

Training rows keep the training weights. The rows for scoring keep only what the adopted
version calls evaluation: no estimated ball is among them.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import Arrays
from ..training.data import check_teacher
from .inputs import SPLITS, AllMatchInputs, recording_of
from .skeletons import AllMatchSkeletons

VERSION = "allmatch-teacher-v1"
ADOPTED = "teacher-20261228-v1-teacher"
ADOPTED_SHA = "aef25d017c7c11dd8784c11a65cf68278b9f3a8507b6e8aae8be1c7bdca0acf1"
PER_TIME = (
    "player_position",
    "root_6d",
    "body_6d",
    "player_smpl_valid",
    "player_weight",
    "player_pelvis_weight",
    "player_position_smoothed",
    "player_kp_3d",
    "player_kp_3d_vis",
)
PER_PLAYER = (
    "smpl_betas",
    "scale",
    "body_camera",
    "body_camera_matches",
    "player_track_ids",
)
SCENE = (
    "frame",
    "cam0_frame",
    "pts",
    "ball_3d",
    "ball_weight",
    "ball_in_play",
    "ball_intervals",
    "ball_contact_intervals",
)
JOINTS = 4  # shared by the input and the label, for a time to count
CLEAR = 2.0  # A time speaks for an order if the other one is this much farther.
DECIDED = 2 / 3  # of all shared times


def projected(kp: NDArray[Any], table: Arrays) -> NDArray[np.float64]:
    points = kp @ table["R"].T + table["t"]
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels: NDArray[np.float64] = (points @ table["K"].T)[..., :2] / points[..., 2:]
    return np.where(points[..., 2:] > 0, pixels, np.nan)


def distances(pose: Arrays, labels: Arrays, table: Arrays) -> NDArray[np.float64]:
    """[time, input slot, label slot, joint] in pixels. NaN unless both have the joint."""
    uv = projected(labels["player_kp_3d"], table)
    gap = np.linalg.norm(pose["uv"][:, :, None] - uv[:, None], axis=-1)
    both = pose["valid"][:, :, None] & labels["player_kp_3d_vis"][:, None]
    result: NDArray[np.float64] = np.where(both, gap, np.nan)
    return result


def median(values: NDArray[np.float64]) -> float | None:
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else None


def compare(gap: NDArray[np.float64], first: int) -> tuple[bool, Row]:
    """Whether the labels of slots ``first`` and ``first + 1`` change places."""
    own = np.stack([gap[:, first + i, first + i] for i in (0, 1)], 1)
    partner = np.stack([gap[:, first + i, first + 1 - i] for i in (0, 1)], 1)
    kept, swapped = median(own), median(partner)
    enough = (np.isfinite(own) & np.isfinite(partner)).sum(-1) >= JOINTS
    here, there = (np.nanmedian(x[enough], axis=-1) for x in (own, partner))
    swap = kept is not None and swapped is not None and swapped < kept
    near, far = (there, here) if swap else (here, there)
    share = float((near * CLEAR < far).mean()) if len(near) else None
    decided = share is not None and share >= DECIDED
    swap = swap and decided
    crossed = here * CLEAR < there if swap else there * CLEAR < here
    # The label that each of the two input slots shows most of the time.
    medians = [[median(x[:, slot]) for x in (own, partner)] for slot in (0, 1)]
    shown = [
        slot if a < b else 1 - slot
        for slot, (a, b) in enumerate(medians)
        if a is not None and b is not None
    ]
    return swap, dict(
        kept_px=kept,
        swapped_px=swapped,
        agreeing_times=share,
        shared_times=int(enough.sum()),
        decided=decided,
        # After the choice: the input of a slot shows the partner of its label.
        crossed_times=int(crossed.sum()),
        one_person_in_both=len(shown) == 2 and shown[0] == shown[1],
    )


def slot_order(
    row: Row, pose: Arrays, labels: Arrays, table: Arrays
) -> tuple[list[int], Row]:
    """The adopted slot of the labels for every input slot, and what decided it."""
    order, sides = list(range(4)), {}
    if row["players_per_side"] == 1:
        for first, name in ((0, "near"), (2, "far")):
            held = pose["player_slots"][first : first + 2]
            given = labels["player_slots"][first : first + 2]
            if held.sum() != 1 or given.sum() != 1:
                raise ValueError(f"{row['file']}: expected one {name} player")
            if held.argmax() != given.argmax():
                order[first : first + 2] = [first + 1, first]
        gap = distances(pose, labels, table)
        for first, name in ((0, "near"), (2, "far")):
            slot = first + int(pose["player_slots"][first : first + 2].argmax())
            sides[name] = dict(kept_px=median(gap[:, slot, order[slot]]))
        return order, sides
    if not (pose["player_slots"].all() and labels["player_slots"].all()):
        raise ValueError(f"{row['file']}: expected four players")
    gap = distances(pose, labels, table)
    for first, name in ((0, "near"), (2, "far")):
        swap, sides[name] = compare(gap, first)
        if swap:
            order[first : first + 2] = [first + 1, first]
    return order, sides


def in_input_slots(labels: Arrays, order: Sequence[int], *, scoring: bool) -> Arrays:
    """The arrays that the readers use. ``scoring`` replaces the training weights."""
    given = dict(labels)
    if scoring:
        given["ball_weight"] = given["eval_ball"].astype(np.float32)
        given["player_smpl_valid"] = given["eval_pose"]
        given["player_weight"] = given["eval_pose"].astype(np.float32)
        given["player_pelvis_weight"] = given["eval_pelvis"].astype(np.float32)
        given["player_position_smoothed"] = given["eval_pelvis"] & ~given["eval_pose"]
    index = list(order)
    return {
        **{key: given[key] for key in SCENE},
        **{key: given[key][:, index] for key in PER_TIME},
        **{key: given[key][index] for key in PER_PLAYER},
    }


def counted(labels: Arrays) -> Row:
    return dict(
        valid_players=int(labels["player_smpl_valid"].sum()),
        located_players=int(labels["player_pelvis_weight"].sum()),
        ball_frames=int(labels["ball_weight"].sum()),
    )


class Adopted:
    """The version that was adopted on 2026-12-28. It is only read."""

    def __init__(self, directory: Path, digest: str = ADOPTED_SHA):
        self.directory, self.sha256 = directory.resolve(strict=True), digest
        doc = FileRef(self.directory / "manifest.json", digest).read_json()
        if doc["schema_version"] != 1 or doc["version"] != ADOPTED:
            raise ValueError("Expected the adopted teacher version")
        self.records: dict[str, Row] = {r["file"]: r for r in doc["examples"]}

    def read(self, row: Row, table: Arrays) -> tuple[Row, Arrays]:
        record = self.records[row["file"]]
        if (
            SPLITS.get(record["role"]) != row["split"]
            or record["input"]["sha256"] != row["sha256"]
            or any(
                record[k] != row[k]
                for k in ("clip", "camera", "frames", "num_frames", "media_sha256")
            )
        ):
            raise ValueError(f"{row['file']}: labels of another view or role")
        path = FileRef(self.directory / row["file"], record["sha256"]).verify()
        with np.load(path, allow_pickle=False) as z:
            labels = dict(z)
        check_teacher(labels, table, row, record)
        if (
            not np.array_equal(labels["pts"], table["pts"])
            or labels["player_slots"].tolist() != record["player_slots"]
            or labels["player_pelvis_weight"][:, ~labels["player_slots"]].any()
            or (labels["eval_ball"] & labels["ball_estimated"]).any()
            or (labels["eval_ball"] & (labels["ball_weight"] == 0)).any()
        ):
            raise ValueError(f"{row['file']}: unexpected labels for scoring or slots")
        return record, labels


def summary(examples: Sequence[Row]) -> Row:
    """The views where names were matched with the answer in hand, by split."""
    result = {}
    for split in ("train", "val"):
        rows = [r for r in examples if r["split"] == split]
        doubles = [r for r in rows if "decided" in r["sides"]["near"]]

        def named(key: str, value: bool, rows: list[Row] = doubles) -> list[str]:
            return [
                f"{Path(r['file']).stem}/{side}"
                for r in rows
                for side, found in r["sides"].items()
                if found[key] is value
            ]

        result[split] = dict(
            views=len(rows),
            doubles=len(doubles),
            # Singles: only the empty slot differs, which no person can fill.
            singles_moved=sum(
                r["order"] != [0, 1, 2, 3] for r in rows if r not in doubles
            ),
            reordered=[
                Path(r["file"]).stem for r in doubles if r["order"] != [0, 1, 2, 3]
            ],
            undecided=named("decided", False),
            one_person_in_both=named("one_person_in_both", True),
            crossed_times=sum(
                side["crossed_times"] for r in doubles for side in r["sides"].values()
            ),
            shared_times=sum(
                side["shared_times"] for r in doubles for side in r["sides"].values()
            ),
        )
    return result


def build(
    source: AllMatchInputs,
    rows: Sequence[Row],
    adopted: Adopted,
    skeletons: AllMatchSkeletons,
    output: Path,
) -> Row:
    examples = []
    with publish(output) as pending:
        for row in rows:
            table = source.read(row)
            _, labels = adopted.read(row, table)
            pose = skeletons.arrays(row, table)
            order, sides = slot_order(row, pose, labels, table)
            arrays = in_input_slots(labels, order, scoring=row["split"] != "train")
            count = counted(arrays)
            check_teacher(arrays, table, row, count)
            path = pending / row["file"]
            np.savez(path, **arrays)
            examples.append(
                dict(
                    file=row["file"],
                    split=row["split"],
                    sha256=file_sha256(path),
                    input_sha256=row["sha256"],
                    skeleton_sha256=skeletons.records[row["file"]]["sha256"],
                    adopted_sha256=adopted.records[row["file"]]["sha256"],
                    weights="training" if row["split"] == "train" else "evaluation",
                    order=order,
                    sides=sides,
                    **count,
                )
            )
        found = summary(examples)
        save_json(
            dict(
                schema_version=1,
                version=VERSION,
                inputs_sha256=source.manifest_sha,
                adopted_sha256=adopted.sha256,
                skeletons_sha256=skeletons.sha256,
                recordings=sorted({recording_of(r["clip"]) for r in rows}),
                rule=dict(joints=JOINTS, clear=CLEAR, decided=DECIDED),
                slots=found,
                examples=examples,
            ),
            pending / "manifest.json",
        )
    return dict(sha256=str(file_sha256(output / "manifest.json")), slots=found)


class AllMatchTeacher:
    def __init__(
        self, source: AllMatchInputs, directory: Path, skeletons: AllMatchSkeletons
    ):
        self.directory = directory.resolve(strict=True)
        self.sha256 = str(file_sha256(self.directory / "manifest.json"))
        doc = FileRef(self.directory / "manifest.json", self.sha256).read_json()
        if (
            doc["schema_version"] != 1
            or doc["version"] != VERSION
            or doc["inputs_sha256"] != source.manifest_sha
            or doc["adopted_sha256"] != ADOPTED_SHA
            or doc["skeletons_sha256"] != skeletons.sha256
        ):
            raise ValueError(f"{directory}: not the labels of these inputs and slots")
        self.records: dict[str, Row] = {r["file"]: r for r in doc["examples"]}
        self.slots: Row = doc["slots"]

    def read(self, row: Row, table: Arrays, slots: Sequence[bool]) -> Arrays:
        record = self.records[row["file"]]
        weights = "training" if row["split"] == "train" else "evaluation"
        path = FileRef(self.directory / row["file"], record["sha256"]).verify()
        with np.load(path, allow_pickle=False) as z:
            labels = dict(z)
        check_teacher(labels, table, row, record)
        empty = ~np.array(slots)
        if (
            record["input_sha256"] != row["sha256"]
            or record["weights"] != weights
            or record != {**record, **counted(labels)}
            or labels["player_pelvis_weight"][:, empty].any()
            or labels["player_kp_3d_vis"][:, empty].any()
        ):
            raise ValueError(f"{row['file']}: other weights, or labels in empty slots")
        return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "adopted", "skeletons", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--only", nargs="+", help="recordings or clips, for a look")
    args = parser.parse_args()
    source = AllMatchInputs(args.inputs)
    rows = source.rows if args.only is None else source.select(args.only)
    print(
        build(
            source,
            rows,
            Adopted(args.adopted),
            AllMatchSkeletons(source, args.skeletons),
            args.output.resolve(),
        )
    )


if __name__ == "__main__":
    main()

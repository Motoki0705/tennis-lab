"""The adopted 3D labels of all matches, for a model that sees the video alone.

No 2D detection says who is who, so the slots follow one rule on the labels and the side
of the camera. It is that of the reviewed teacher of match_001, which E005 learned from.
Seen from the camera, the near players are in slots 0 and 1, the far ones in 2 and 3. Of
two partners the one farther to the left on the court comes first, at the first time when
both have a pose. The order holds for the whole clip, also after they change places. In
singles the player of a side takes the first of its slots.

The adopted version has these slots already. ``build`` applies the rule again to every
view and stops if one of them disagrees. It never changes an order.

Training rows keep the training weights. The rows for scoring keep only what the adopted
version calls evaluation: no estimated ball is among them.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..features.inputs import Row
from ..generate_dataset.dataset import publish
from ..generate_dataset.inputs import Arrays
from ..generate_dataset.players import slot_order
from ..training.data import check_teacher
from .inputs import SPLITS, AllMatchInputs, occupied, recording_of

VERSION = "allmatch-teacher-v2"
RULE = "generate_dataset.players.slot_order, singles in slots 0 and 2"
ADOPTED = "teacher-20261228-v1-teacher"
ADOPTED_SHA = "aef25d017c7c11dd8784c11a65cf68278b9f3a8507b6e8aae8be1c7bdca0acf1"
USED = (
    "frame",
    "cam0_frame",
    "pts",
    "ball_3d",
    "ball_weight",
    "ball_in_play",
    "ball_intervals",
    "ball_contact_intervals",
    "player_position",
    "root_6d",
    "body_6d",
    "player_smpl_valid",
    "player_weight",
    "player_pelvis_weight",
    "player_position_smoothed",
    "player_kp_3d",
    "player_kp_3d_vis",
    "smpl_betas",
    "scale",
    "body_camera",
    "body_camera_matches",
    "player_track_ids",
)
PAIRS = (("near", 0), ("far", 2))


def check_slots(row: Row, labels: Arrays) -> dict[str, Row]:
    """Stop unless the rule gives the slots that ``labels`` have.

    For doubles the result says how the two partners of a side stand to each other.
    """
    name, position = row["file"], labels["player_position"]
    if labels["player_slots"].tolist() != list(occupied(row)):
        raise ValueError(f"{name}: players in other slots than the format of the match")
    if row["players_per_side"] == 1:
        for (side, slot), sign in zip(PAIRS, (-1, 1), strict=True):
            y = position[labels["player_pelvis_weight"][:, slot] > 0, slot, 1]
            if (np.sign(y) * sign).sum() <= 0:
                raise ValueError(f"{name}: the {side} player is not on that side")
        return {}
    posed = labels["player_smpl_valid"]
    order = slot_order(position.swapaxes(0, 1), posed.T).tolist()
    if order != [0, 1, 2, 3]:
        raise ValueError(f"{name}: the rule gives the players in the order {order}")
    sides = {}
    for side, first in PAIRS:
        times = np.flatnonzero(posed[:, first] & posed[:, first + 1])
        gap = position[times, first + 1, 0] - position[times, first, 0]
        sides[side] = dict(
            first_time=int(times[0]),
            first_gap_m=float(gap[0]),
            shared_times=len(times),
            # The slots follow the people when they change places.
            changed_times=int((gap < 0).sum()),
        )
    return sides


class SamePeople:
    """The views of a clip have to agree: from the other side the order is reversed."""

    def __init__(self) -> None:
        self.clips: dict[str, list[int]] = {}

    def add(self, row: Row, labels: Arrays, table: Arrays) -> None:
        people = labels["player_track_ids"][labels["player_slots"]].tolist()
        if table["half_turn"]:
            people.reverse()
        if self.clips.setdefault(row["clip"], people) != people:
            raise ValueError(
                f"{row['file']}: other views of the clip order the players otherwise"
            )


def as_used(labels: Arrays, *, scoring: bool) -> Arrays:
    """The arrays that the readers use. ``scoring`` replaces the training weights."""
    given = dict(labels)
    if scoring:
        given["ball_weight"] = given["eval_ball"].astype(np.float32)
        given["player_smpl_valid"] = given["eval_pose"]
        given["player_weight"] = given["eval_pose"].astype(np.float32)
        given["player_pelvis_weight"] = given["eval_pelvis"].astype(np.float32)
        given["player_position_smoothed"] = given["eval_pelvis"] & ~given["eval_pose"]
    return {key: given[key] for key in USED}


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
    """How the two partners of a side stand to each other in doubles, by split."""
    result = {}
    for split in ("train", "val"):
        rows = [r for r in examples if r["split"] == split]
        sides = [side for r in rows for side in r["sides"].values()]
        result[split] = dict(
            views=len(rows),
            doubles=sum(bool(r["sides"]) for r in rows),
            sides=len(sides),
            smallest_first_gap_m=min((s["first_gap_m"] for s in sides), default=None),
            latest_first_time=max((s["first_time"] for s in sides), default=None),
            shared_times=sum(s["shared_times"] for s in sides),
            changed_times=sum(s["changed_times"] for s in sides),
            sides_changed_over_quarter=sum(
                s["changed_times"] > s["shared_times"] / 4 for s in sides
            ),
            sides_changed_over_half=sum(
                s["changed_times"] > s["shared_times"] / 2 for s in sides
            ),
        )
    return result


def build(
    source: AllMatchInputs, rows: Sequence[Row], adopted: Adopted, output: Path
) -> Row:
    examples = []
    people = SamePeople()
    with publish(output) as pending:
        for row in rows:
            table = source.read(row)
            _, labels = adopted.read(row, table)
            sides = check_slots(row, labels)
            people.add(row, labels, table)
            arrays = as_used(labels, scoring=row["split"] != "train")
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
                    adopted_sha256=adopted.records[row["file"]]["sha256"],
                    weights="training" if row["split"] == "train" else "evaluation",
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
                recordings=sorted({recording_of(r["clip"]) for r in rows}),
                slots=dict(rule=RULE, **found),
                examples=examples,
            ),
            pending / "manifest.json",
        )
    return dict(sha256=str(file_sha256(output / "manifest.json")), slots=found)


class AllMatchTeacher:
    def __init__(self, source: AllMatchInputs, directory: Path):
        self.directory = directory.resolve(strict=True)
        self.sha256 = str(file_sha256(self.directory / "manifest.json"))
        doc = FileRef(self.directory / "manifest.json", self.sha256).read_json()
        if (
            doc["schema_version"] != 1
            or doc["version"] != VERSION
            or doc["inputs_sha256"] != source.manifest_sha
            or doc["adopted_sha256"] != ADOPTED_SHA
            or doc["slots"]["rule"] != RULE
        ):
            raise ValueError(f"{directory}: not the labels of these inputs")
        self.records: dict[str, Row] = {r["file"]: r for r in doc["examples"]}
        self.slots: Row = doc["slots"]

    def read(self, row: Row, table: Arrays) -> Arrays:
        record = self.records[row["file"]]
        weights = "training" if row["split"] == "train" else "evaluation"
        path = FileRef(self.directory / row["file"], record["sha256"]).verify()
        with np.load(path, allow_pickle=False) as z:
            labels = dict(z)
        check_teacher(labels, table, row, record)
        empty = ~np.array(occupied(row))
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
    for name in ("inputs", "adopted", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--only", nargs="+", help="recordings or clips, for a look")
    args = parser.parse_args()
    source = AllMatchInputs(args.inputs)
    rows = source.rows if args.only is None else source.select(args.only)
    print(build(source, rows, Adopted(args.adopted), args.output.resolve()))


if __name__ == "__main__":
    main()

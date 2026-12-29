"""Which contacts an AI looks at, and why. Written before any of the pictures is seen.

Five lists of moments, and the pictures do not say from which one a strip comes:

- ``verify``: every contact in play that was computed from the 3D ball
- ``retime``: contacts of match_001 that are more than 1.5 frames from where the flights
  of the 3D ball meet, or where these do not meet
- ``kink``: jumps of the 3D ball in play without a recorded contact
- ``after``: the last contact of every other play, for the 6 frames behind it
- ``control``: 60 shots and bounces of 002, 003 and 007 to compare the times of two readers

and one list of shots in doubles, in a random order, that needs the hitter and the hand:

- ``sample``: 150 training shots by match, side and stroke. Every group has at least three
- ``unresolved``: training shots for which the rule on distances names nobody
- ``val``: every shot of the validation clips of match_001
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import save_json

from ..allmatch.inputs import AllMatchInputs
from ..features.inputs import Row
from .native import Native, shifts, unmatched
from .sources import ClipRecord, Contact, RecordedContacts

SEED = 4891
SAMPLE = 150
SMALLEST = 3  # shots of one group, or all that it has
LATE = 1.5  # frames as filmed
CONTROL = 60
SECOND = ("match_002", "match_003", "match_007")


def stroke(subtype: str | None) -> str:
    """serve, groundstroke, volley or smash."""
    return "unknown" if subtype is None else subtype.split("_")[0]


def shares(sizes: Mapping[str, int], total: int) -> dict[str, int]:
    """In proportion to the groups, but none below ``SMALLEST``. The largest gives way."""
    whole = sum(sizes.values())
    if total > whole:
        raise ValueError("Fewer shots than asked for")
    share = {
        name: min(n, max(SMALLEST, round(total * n / whole)))
        for name, n in sizes.items()
    }
    while (over := sum(share.values()) - total) != 0:
        step = -1 if over > 0 else 1
        free = [n for n in share if step < 0 or share[n] < sizes[n]]
        share[max(free, key=lambda n: (share[n], n))] += step
    return share


def sample(shots: Sequence[Row], total: int, seed: int = SEED) -> list[Row]:
    groups: dict[str, list[Row]] = defaultdict(list)
    for shot in shots:
        groups[shot["group"]].append(shot)
    count = shares({k: len(v) for k, v in groups.items()}, total)
    draw = random.Random(seed)
    return [s for k in sorted(groups) for s in draw.sample(groups[k], count[k])]


def moment(record: ClipRecord, contact: Contact, why: str) -> Row:
    return dict(clip=record.clip, frame=contact.frame, id=contact.id, why=why)


def moments(record: ClipRecord, native: Native) -> list[Row]:
    inside = record.inside()
    found = []
    if record.source == "computed":
        # A contact that was put outside the point can still lie in the play.
        found = [
            moment(record, c, "verify")
            for c in record.contacts
            if any(a <= c.frame <= b for a, b in record.play)
        ]
    elif record.match == "match_001":
        late = shifts(record, native)
        found = [
            moment(record, c, "retime")
            for c in inside
            if (shift := late[c.id]) is None or abs(shift) > LATE
        ]
    known = {row["id"] for row in found}
    lasts = set()
    for first, last in record.play:
        own = [c for c in inside if first <= c.frame <= last]
        if own:
            lasts.add(own[-1].id)
            if own[-1].id not in known:
                found.append(moment(record, own[-1], "after"))
    for kink in unmatched(record, native):
        found.append(dict(clip=record.clip, frame=kink.frame, id=None, why="kink"))
    # Behind the last contact of a play nothing is known yet, so more is drawn of it.
    return sorted(
        (row | dict(last=row["id"] in lasts) for row in found), key=lambda r: r["frame"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True, help="adopted version")
    parser.add_argument("--match001", type=Path, required=True, help="ball_events")
    parser.add_argument("--imports", type=Path, required=True, help="match_NNN/*.json")
    parser.add_argument("--output", type=Path, required=True, help="a new JSON file")
    args = parser.parse_args()
    lock = args.teacher / "inputs-lock.json"
    source = RecordedContacts(
        AllMatchInputs(args.inputs),
        FileRef(lock, file_sha256(lock)),
        args.match001,
        args.imports,
    )
    looks: list[Row] = []
    shots: list[Row] = []
    others: list[Row] = []
    for record in source.all():
        native = Native(args.teacher, record.match, record.clip)
        looks += moments(record, native)
        if record.split == "train" and record.match in SECOND:
            chosen_here = {row["id"] for row in looks if row["clip"] == record.clip}
            others += [
                moment(record, c, "control") | dict(last=False)
                for c in record.inside()
                if c.kind != "net" and c.id not in chosen_here
            ]
        for contact in record.inside():
            if contact.kind != "shot" or record.players_per_side == 1:
                continue
            kind = stroke(contact.subtype)
            # There are few of either, and both are hit in the air.
            kind = "air" if kind in ("volley", "smash") else kind
            rule = native.hitter(contact)
            shots.append(
                dict(
                    moment(record, contact, record.split),
                    split=record.split,
                    group=f"{record.match}/{contact.side}/{kind}",
                    resolved=rule.resolution_status == "resolved",
                )
            )
    train = [s for s in shots if s["split"] == "train"]
    chosen = {(s["clip"], s["id"]) for s in sample(train, SAMPLE)}
    asked = []
    for shot in shots:
        why = [
            name
            for name, holds in (
                ("sample", (shot["clip"], shot["id"]) in chosen),
                ("unresolved", shot["split"] == "train" and not shot["resolved"]),
                ("val", shot["split"] == "val"),
            )
            if holds
        ]
        if why:
            asked.append(
                {k: shot[k] for k in ("clip", "frame", "id", "group")} | {"why": why}
            )
    random.Random(SEED).shuffle(asked)
    looks += random.Random(SEED).sample(others, CONTROL)
    looks = [dict(tag=f"T{i:03d}", **row) for i, row in enumerate(looks)]
    asked = [dict(tag=f"H{i:03d}", **row) for i, row in enumerate(asked)]
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(
        dict(
            schema_version=1,
            inputs_sha256=source.inputs.manifest_sha,
            lock_sha256=file_sha256(lock),
            seed=SEED,
            moments=looks,
            hitters=asked,
        ),
        args.output,
    )
    for name in ("verify", "retime", "after", "kink", "control"):
        print(name, sum(row["why"] == name for row in looks))
    print(
        {
            n: sum(n in row["why"] for row in asked)
            for n in ("sample", "unresolved", "val")
        }
    )
    print("shots", len(asked), "groups", len(np.unique([s["group"] for s in train])))


if __name__ == "__main__":
    main()

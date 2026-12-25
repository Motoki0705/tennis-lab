"""What the single-view skeletons keep of each player, against the three-view identity.

Reports the version in use and, beside it, the joining rule of match_001. The
triangulated identity only judges here. No score of a scene model enters.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json

from ..features.inputs import Row
from ..skeleton.build import observe
from .inputs import MeijiInputs
from .players import load_tracked
from .skeletons import RULES, MeijiSkeletons, index_of, view_of

SAME_PERSON = 0.5


def shared(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over the smaller box: a box cut at the hips is the same person."""
    size = np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2])
    area = np.minimum(*((x[:, 2:] - x[:, :2]).prod(1) for x in (a, b)))
    ratio: np.ndarray = size.clip(0).prod(1) / area
    return ratio


def count(one: np.ndarray, three: np.ndarray, boxes: np.ndarray) -> dict[str, int]:
    """Detector rows of one player over time, -1 when absent."""
    both = np.flatnonzero((one >= 0) & (three >= 0) & (one != three))
    same = shared(boxes[one[both]], boxes[three[both]]) >= SAME_PERSON
    return dict(
        times=len(one),
        three_views=int((three >= 0).sum()),
        missed=int(((one < 0) & (three >= 0)).sum()),
        other_box=int(same.sum()),
        other_person=int((~same).sum()),
        only_single_view=int(((one >= 0) & (three < 0)).sum()),
    )


def compare(
    source: MeijiInputs,
    rows: Sequence[Row],
    stores: Path,
    checkpoint: Path,
    skeletons: MeijiSkeletons,
    players: Path,
) -> list[Row]:
    result = []
    for row in rows:
        table = source.read(row)
        view = view_of(index_of(stores, row["clip"]), row)
        boxes = view.component("person_detection").get("boxes_xyxy")
        tracked = load_tracked(players, row["clip"])["rows"]
        camera = int(row["camera"].removeprefix("cam"))
        arrays = dict(
            image=skeletons.arrays(row, table),
            ground=observe(view, table, checkpoint, per_side=1, joining="ground")[0],
        )
        for far in (False, True):
            # Player 0 stands on the negative side of the court, player 1 opposite.
            player = int(far != bool(table["half_turn"]))
            three = tracked[player, camera, table["frame"]]
            for joining, found in arrays.items():
                # One slot per side is filled, the other holds -1.
                one = found["rows"][:, 2 * far : 2 * far + 2].max(1)
                result.append(
                    dict(
                        clip=row["clip"],
                        camera=row["camera"],
                        side="far" if far else "near",
                        joining=joining,
                        **count(one, three, boxes),
                    )
                )
    return result


def totals(cases: Sequence[Row], *keys: str) -> list[Row]:
    groups: dict[tuple[str, ...], Counter[str]] = {}
    for case in cases:
        group = groups.setdefault(tuple(case[k] for k in keys), Counter())
        group.update({k: v for k, v in case.items() if isinstance(v, int)})
    return [
        dict(zip(keys, key, strict=True), **group)
        for key, group in sorted(groups.items())
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "stores", "aflink", "skeletons", "players", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = MeijiInputs(args.inputs)
    digest = file_sha256(args.skeletons / "manifest.json")
    skeletons = MeijiSkeletons(source, args.skeletons, digest)
    cases = compare(
        source,
        source.trial() if args.trial else source.rows,
        args.stores,
        args.aflink,
        skeletons,
        args.players,
    )
    summary = totals(cases, "joining", "side", "camera")
    save_json(
        dict(
            skeletons_sha256=digest,
            players_sha256=file_sha256(args.players / "manifest.json"),
            rules=RULES,
            same_person=SAME_PERSON,
            totals=summary,
            cases=cases,
        ),
        args.output,
    )
    for total in totals(cases, "joining") + summary:
        print(*(f"{k}={v}" for k, v in total.items()))


if __name__ == "__main__":
    main()

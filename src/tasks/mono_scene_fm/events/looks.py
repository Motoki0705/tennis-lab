"""Draw the strips of the chosen contacts, and keep what was read from them.

``draw`` writes one strip for each tag and ``pages`` puts them on pages. ``keep`` takes the
judgements as lines of text, checks them, and writes them with the time of the day. A tag
that was judged once cannot be judged again: a correction is a line of a second file with
its reason (``keep --corrects``), and ``draw --again`` draws moments closer for it.

A line about a moment is ``tag kind offset width [note]``. The kind is shot, bounce, net,
none or unsure, the offset counts the frames of cam0 from the picture called 0, and the
contact lies within the width. A line about a hitter is ``tag letter hand [note]``: one of
PQRS, or ``unsure``, and left, right, both or unknown.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import cv2

from src.tennis_scene.analytics.ingest.input_files import file_sha256

from ..allmatch.inputs import AllMatchInputs
from ..features.inputs import Row
from .sheets import (
    Picture,
    Scene,
    Task,
    closer_strip,
    hitter_strip,
    media_of,
    save,
    shown,
    timing_strip,
)

MOMENTS = ("shot", "bounce", "net", "none", "unsure")
LETTERS = ("P", "Q", "R", "S", "unsure")
HANDS = ("left", "right", "both", "unknown")


def task_of(row: Row) -> Task:
    return Task(row["tag"], row["clip"], row["frame"])


def draw(args: argparse.Namespace) -> None:
    source = AllMatchInputs(args.inputs)
    media = media_of(args.teacher, file_sha256(args.teacher / "teacher/manifest.json"))
    rows = {r["clip"]: r for r in source.rows}
    tasks = json.loads(args.tasks.read_text())
    by_clip: dict[str, list[tuple[str, Row]]] = defaultdict(list)
    for kind in ("moments", "hitters"):
        for row in tasks[kind]:
            if args.again is None or row["tag"] in args.again:
                by_clip[row["clip"]].append((kind, row))
    part, parts = map(int, args.part.split("/"))
    args.output.mkdir(parents=True, exist_ok=True)
    for clip in sorted(by_clip)[part::parts]:
        left = [
            (kind, row, path)
            for kind, row in by_clip[clip]
            if not (path := args.output / f"{row['tag']}.png").exists()
        ]
        if not left:
            continue
        scene = Scene(source, args.teacher, media, rows[clip])
        for kind, row, path in left:
            if kind == "hitters":
                strip = hitter_strip(scene, task_of(row))
            elif args.again is not None:
                strip = closer_strip(scene, task_of(row))
            else:
                strip = timing_strip(scene, task_of(row), last=row["last"])
            save([strip], path)


def pages(args: argparse.Namespace) -> None:
    """The order of the tags. A page is full at 1,560 pixels.

    A strip that is not drawn yet ends the kind: full pages before it do not change later.
    """
    tasks = json.loads(args.tasks.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    for kind in ("moments", "hitters"):
        page: list[Picture] = []
        height = count = 0
        for row in [*tasks[kind], None]:
            strip = None
            if row is not None:
                strip = cv2.imread(str(args.strips / f"{row['tag']}.png"))
                if strip is None:
                    print("stopped before", row["tag"], "which is not drawn")
                    break
            if page and (strip is None or height + len(strip) > 1560):
                save(page, args.output / f"{kind}-{count:03d}.jpg")
                page, height, count = [], 0, count + 1
            if strip is not None:
                page.append(strip)
                height += len(strip)
        print(kind, count, "pages")


def judgement(line: str, tasks: Mapping[str, Row]) -> Row:
    tag, first, *rest = line.split(maxsplit=4 if line.startswith("T") else 3)
    row = tasks[tag]
    if tag.startswith("T"):
        kind = {"s": "shot", "b": "bounce", "n": "net", "x": "none", "?": "unsure"}.get(
            first, first
        )
        if kind not in MOMENTS:
            raise ValueError(line)
        found: Row = dict(tag=tag, clip=row["clip"], kind=kind)
        if kind in ("shot", "bounce", "net"):
            offset, width = float(rest.pop(0)), float(rest.pop(0))
            if not (-6 <= offset <= 8 and 0 < width <= 6):
                raise ValueError(line)
            found |= dict(frame=shown(task_of(row)) + offset, half_width=width)
        return found | dict(note=" ".join(rest))
    letter = {"?": "unsure"}.get(first, first)
    hand = {"l": "left", "r": "right", "b": "both", "?": "unknown"}.get(
        rest[0], rest[0]
    )
    if letter not in LETTERS or hand not in HANDS:
        raise ValueError(line)
    return dict(
        tag=tag, clip=row["clip"], letter=letter, hand=hand, note=" ".join(rest[1:])
    )


def keep(args: argparse.Namespace) -> None:
    doc = json.loads(args.tasks.read_text())
    tasks = {r["tag"]: r for kind in ("moments", "hitters") for r in doc[kind]}
    known = set()
    if args.output.exists():
        known = {
            json.loads(line)["tag"] for line in args.output.read_text().splitlines()
        }
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    lines = [x for x in args.lines.read_text().splitlines() if x.strip()]
    found = [judgement(line, tasks) | dict(saved_at=now) for line in lines]
    tags = [row["tag"] for row in found]
    if len(set(tags)) != len(tags) or known & set(tags):
        raise ValueError(f"Judged twice: {sorted(known & set(tags))}")
    if args.corrects is not None:
        first = {json.loads(x)["tag"] for x in args.corrects.read_text().splitlines()}
        if bad := [r["tag"] for r in found if r["tag"] not in first or not r["note"]]:
            raise ValueError(f"Not judged before, or without a reason: {bad}")
    with args.output.open("a") as file:
        for row in found:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    left = [t for t in tasks if t not in known | set(tags)]
    print(len(found), "kept,", len(left), "left, next", left[:1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    commands = parser.add_subparsers(required=True)
    one = commands.add_parser("draw")
    one.add_argument("--inputs", type=Path, required=True)
    one.add_argument("--teacher", type=Path, required=True)
    one.add_argument("--part", default="0/1", help="i/n of the clips")
    one.add_argument("--again", nargs="+", help="only these tags, moments closer")
    one.set_defaults(run=draw)
    two = commands.add_parser("pages")
    two.add_argument("--strips", type=Path, required=True)
    two.set_defaults(run=pages)
    three = commands.add_parser("keep")
    three.add_argument("--lines", type=Path, required=True)
    three.add_argument("--corrects", type=Path, help="the first judgements")
    three.set_defaults(run=keep)
    for command in (one, two, three):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

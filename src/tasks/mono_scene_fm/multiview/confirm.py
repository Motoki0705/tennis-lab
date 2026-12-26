"""The points of a proposal with the answers of a person.

A person was asked for every release and for the ends in doubt. The other ends stay as
calculated, and the manifest names them. A point that began before the clip starts at
its first frame, however the person gave that answer.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.tennis_scene.analytics.ingest.input_files import FileRef, file_sha256
from src.utils.io import load_json, save_json

from ..features.inputs import Row
from ..generate_dataset.dataset import publish

VERSION = "events-v2"
KINDS = ("release", "end")
ASKED = dict(
    kind="kind",
    clip="clip",
    point="point",
    serve_id="serve_id",
    serve_frame="serve_frame",
    calculated="calculated",
    proposal="ai_proposal",
    verdict="ai_verdict",
)  # field of the question -> the same field in the answer


def decided(item: Row, answer: Row) -> int:
    """The frame that the person chose. Release 0 is also "before the clip"."""
    name, choice, frame = item["task_id"], answer["decision"], answer["frame"]
    if any(item[a] != answer[b] for a, b in ASKED.items()):
        raise ValueError(f"{name}: the answer belongs to another question")
    if choice == "before_clip" and item["kind"] == "release" and frame is None:
        return 0
    if choice not in ("accept", "frame") or type(frame) is not int:
        raise ValueError(f"{name}: no usable answer")
    if choice == "accept" and frame != item["proposal"]:
        raise ValueError(f"{name}: accepted another frame than the proposed one")
    return frame


def match(
    items: Sequence[Row], answers: Sequence[Row]
) -> dict[tuple[str, int, str], tuple[str, int]]:
    """Clip, point and kind -> the question and the chosen frame."""
    by_task = {a["task_id"]: a for a in answers}
    if len(by_task) != len(answers) or by_task.keys() != {i["task_id"] for i in items}:
        raise ValueError("Expected exactly one answer to every question")
    result = {
        (i["clip"], i["point"], i["kind"]): (
            i["task_id"],
            decided(i, by_task[i["task_id"]]),
        )
        for i in items
    }
    if len(result) != len(items) or {k for _, _, k in result} - set(KINDS):
        raise ValueError("Two questions about the same frame, or an unknown kind")
    return result


def confirmed(
    points: Sequence[Row], chosen: Mapping[tuple[str, int, str], tuple[str, int]]
) -> list[Row]:
    rows = []
    for p in points:
        key = p["clip"], p["point"]
        if (*key, "release") not in chosen:
            raise ValueError(f"{key}: nobody was asked for the release")
        release_task, release = chosen[*key, "release"]
        end_task, end = chosen.get((*key, "end"), (None, p["end_frame"]))
        rows.append(
            dict(
                clip=p["clip"],
                point=p["point"],
                serve_id=p["serve_id"],
                serve_frame=p["serve_frame"],
                attempt=p["attempt"],
                fault=p["fault"],
                release=dict(frame=release, before_clip=release == 0),
                end_frame=end,
                calculated=dict(
                    release=p["release"]["frame"], end_frame=p["end_frame"]
                ),
                asked=dict(release=release_task, end=end_task),
            )
        )
    if used := chosen.keys() - {
        (p["clip"], p["point"], k) for p in points for k in KINDS
    }:
        raise ValueError(f"Answers for unknown points: {sorted(used)}")
    return rows


def check(points: Sequence[Row], frames: Mapping[str, int]) -> None:
    """Release, serve and end in this order, inside the clip, one point at a time."""
    last: dict[str, int] = {}
    for p in sorted(points, key=lambda p: (p["clip"], p["point"])):
        clip = p["clip"]
        order = (p["release"]["frame"], p["serve_frame"], p["end_frame"])
        if not (last.get(clip, -1) < order[0] < order[1] < order[2] < frames[clip]):
            raise ValueError(f"{clip} point {p['point']}: impossible frames {order}")
        last[clip] = p["end_frame"]


def within(
    events: Mapping[str, Sequence[Row]], points: Sequence[Row]
) -> dict[str, list[Row]]:
    """The contacts stay as calculated. Only a moved end changes which are in play."""
    result = {clip: [dict(e) for e in rows] for clip, rows in events.items()}
    for p in points:
        before, after = p["calculated"]["end_frame"], p["end_frame"]
        for e in result[p["clip"]]:
            if e["point"] == p["point"] and e["frame"] > after:
                e.update(in_point=False, point=None)
            elif before < e["frame"] <= after:
                e.update(in_point=True, point=p["point"])
    return result


def summary(points: Sequence[Row]) -> Row:
    def moved(kind: str, now: Sequence[int]) -> int:
        return sum(p["calculated"][kind] != f for p, f in zip(points, now, strict=True))

    ends = [p for p in points if p["asked"]["end"] is None]
    return dict(
        points=len(points),
        clips=len({p["clip"] for p in points}),
        frames=sum(p["end_frame"] - p["release"]["frame"] + 1 for p in points),
        before_clip=sum(p["release"]["before_clip"] for p in points),
        releases_off_calculation=moved(
            "release", [p["release"]["frame"] for p in points]
        ),
        ends_off_calculation=moved("end_frame", [p["end_frame"] for p in points]),
        ends_not_asked=[f"{p['clip']}#{p['point']}" for p in ends],
    )


def read_answers(path: Path) -> list[Row]:
    """The export of the review page: one record per line, the answer in ``data``."""
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if any(r["id"] != r["data"]["task_id"] for r in records):
        raise ValueError(f"{path}: a record holds the answer to another question")
    return [r["data"] for r in records]


def build(
    proposal: Path, items: Path, answers: Path, balls: Path, output: Path
) -> dict[str, Any]:
    manifest = load_json(proposal / "manifest.json")
    points, events = (
        json.loads(
            FileRef(proposal / name, manifest["files"][name]).verify().read_bytes()
        )
        for name in ("points.json", "events.json")
    )
    if manifest["balls"] != file_sha256(balls / "manifest.json"):
        raise ValueError("The proposal comes from another version of the ball")
    frames = {
        r["clip"]: r["frames"] for r in load_json(balls / "manifest.json")["clips"]
    }
    chosen = match(load_json(items)["items"], read_answers(answers))
    rows = confirmed(points, chosen)
    check(rows, frames)
    counts: dict[str, Any] = summary(rows)
    with publish(output) as pending:
        save_json(rows, pending / "points.json")
        save_json(within(events, rows), pending / "events.json")
        save_json(
            dict(
                schema_version=1,
                version=VERSION,
                status="confirmed",  # see ends_not_asked for what nobody was asked
                time_base=manifest["time_base"],
                balls=manifest["balls"],
                proposal_sha256=file_sha256(proposal / "manifest.json"),
                items_sha256=file_sha256(items),
                answers_sha256=file_sha256(answers),
                code_sha256=file_sha256(Path(__file__)),
                files={
                    name: file_sha256(pending / name)
                    for name in ("points.json", "events.json")
                },
                summary=counts,
            ),
            pending / "manifest.json",
        )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("proposal", "items", "answers", "balls", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    counts = build(args.proposal, args.items, args.answers, args.balls, args.output)
    print(json.dumps(counts, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

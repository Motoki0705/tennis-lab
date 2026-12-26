"""Answers of a person become the points in play. A doubtful answer stops the build."""

import json
from pathlib import Path
from typing import Any

import pytest

from src.tasks.mono_scene_fm.multiview.confirm import build
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import load_json, save_json

FRAMES = {"v/a": 1000, "v/b": 400}


def point(clip: str, index: int, release: int | None, serve: int, end: int) -> dict:
    return dict(
        clip=clip,
        point=index,
        serve_id=f"e{index:03d}",
        serve_frame=serve,
        attempt=1,
        fault=False,
        release=dict(frame=release, before_clip=False, window=[0, 9], clear=True),
        end_frame=end,
        end="out",
    )


POINTS = [
    point("v/a", 0, 20, 90, 300),
    point("v/a", 1, None, 600, 800),  # the calculation found no toss
    point("v/b", 0, 0, 50, 200),
]


def contact(frame: int, index: int | None) -> dict:
    return dict(frame=frame, kind="shot", in_point=index is not None, point=index)


EVENTS = {
    "v/a": [
        *(contact(f, 0) for f in (90, 250, 300)),
        contact(420, None),
        *(contact(f, 1) for f in (600, 800)),
        contact(840, None),
    ],
    "v/b": [contact(50, 0), contact(200, 0)],
}


def question(task: str, row: dict, ai: int | None, verdict: str = "frame") -> dict:
    kind = "release" if task.startswith("T") else "end"
    calculated = row["release"]["frame"] if kind == "release" else row["end_frame"]
    names = ("clip", "point", "serve_id", "serve_frame")
    return dict(
        {n: row[n] for n in names},
        task_id=task,
        kind=kind,
        calculated=calculated,
        proposal=ai,
        verdict=verdict,
    )


ITEMS = [
    question("T0", POINTS[0], 21),
    question("T1", POINTS[1], 531),
    question("T2", POINTS[2], None, "before_clip"),
    question("E0", POINTS[0], 250),
    question("E1", POINTS[1], None, "cannot_tell"),
]
CHOICES: dict[str, tuple[str, int | None]] = dict(
    T0=("accept", 21),
    T1=("accept", 531),
    T2=("before_clip", None),
    E0=("accept", 250),
    E1=("frame", 840),
)


def run(tmp_path: Path, choices: dict, **change: Any) -> Path:
    """``change`` overrides fields of the answer to T0."""
    proposal, balls, output = (tmp_path / n for n in ("proposal", "balls", "out"))
    clips = [dict(clip=c, frames=n) for c, n in FRAMES.items()]
    save_json(dict(clips=clips), balls / "manifest.json")
    files = {"points.json": POINTS, "events.json": EVENTS}
    for name, content in files.items():
        save_json(content, proposal / name)
    save_json(
        dict(
            time_base="cam0",
            balls=file_sha256(balls / "manifest.json"),
            files={n: file_sha256(proposal / n) for n in files},
        ),
        proposal / "manifest.json",
    )
    save_json(dict(items=ITEMS), tmp_path / "items.json")
    lines = []
    for item in ITEMS:
        if item["task_id"] not in choices:
            continue
        decision, frame = choices[item["task_id"]]
        data = dict(item, decision=decision, frame=frame)
        data["ai_proposal"], data["ai_verdict"] = data["proposal"], data["verdict"]
        data |= change if item["task_id"] == "T0" else {}
        lines.append(json.dumps(dict(id=item["task_id"], data=data)))
    (tmp_path / "reviews.jsonl").write_text("\n".join(lines) + "\n")
    build(proposal, tmp_path / "items.json", tmp_path / "reviews.jsonl", balls, output)
    return output


def test_answers_replace_the_calculated_frames(tmp_path: Path) -> None:
    output = run(tmp_path, CHOICES)
    points = load_json(output / "points.json")
    assert [(p["release"]["frame"], p["end_frame"]) for p in points] == [
        (21, 250),
        (531, 840),
        (0, 200),
    ]
    assert [p["release"]["before_clip"] for p in points] == [False, False, True]
    assert points[1]["calculated"] == dict(release=None, end_frame=800)
    events = load_json(output / "events.json")
    inside = {
        c: [(e["frame"], e["point"]) for e in r if e["in_point"]]
        for c, r in events.items()
    }
    assert inside["v/a"] == [(90, 0), (250, 0), (600, 1), (800, 1), (840, 1)]
    manifest = load_json(output / "manifest.json")
    assert manifest["status"] == "confirmed"
    assert manifest["answers_sha256"] == file_sha256(tmp_path / "reviews.jsonl")
    counts = manifest["summary"]
    assert counts["ends_not_asked"] == ["v/b#0"]
    assert (counts["releases_off_calculation"], counts["ends_off_calculation"]) == (
        2,
        2,
    )


def test_first_frame_and_before_the_clip_are_the_same_answer(tmp_path: Path) -> None:
    a = run(tmp_path / "a", CHOICES)
    b = run(tmp_path / "b", CHOICES | dict(T2=("frame", 0)))
    assert load_json(a / "points.json") == load_json(b / "points.json")


@pytest.mark.parametrize(
    ("choices", "change", "message"),
    [
        (dict(T1=None), {}, "exactly one answer"),
        ({}, dict(calculated=19), "another question"),
        (dict(T0=("accept", 22)), {}, "another frame"),
        (dict(E0=("before_clip", None)), {}, "no usable answer"),
        (dict(T0=("frame", None)), {}, "no usable answer"),
        (dict(T0=("frame", 90)), {}, "impossible frames"),  # release at the serve
        (dict(E0=("frame", 80)), {}, "impossible frames"),  # end before the serve
        (dict(T1=("frame", 250)), {}, "impossible frames"),  # the last point's end
        (dict(E1=("frame", 1000)), {}, "impossible frames"),  # after the clip
    ],
)
def test_an_answer_that_cannot_be_right_stops_the_build(
    tmp_path: Path, choices: dict, change: dict, message: str
) -> None:
    given = {k: v for k, v in (CHOICES | choices).items() if v is not None}
    with pytest.raises(ValueError, match=message):
        run(tmp_path, given, **change)
    assert not (tmp_path / "out").exists()

"""Judgements on the way from a line of text to a contact and a player."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from src.tasks.mono_scene_fm.events.looks import keep, task_of
from src.tasks.mono_scene_fm.events.readings import FILES, Readings
from src.tasks.mono_scene_fm.events.sheets import letters, shown
from src.utils.io import save_json

MOMENT = dict(tag="T000", clip="a", frame=300, id="e1", why="after", last=True)
HITTER = dict(tag="H000", clip="a", frame=300, id="e2", group="g", why=["val"])


def write(looks: Path, name: str, *lines: str, first: str | None = None) -> None:
    text = looks / "lines.txt"
    text.write_text("\n".join(lines))
    keep(
        argparse.Namespace(
            tasks=looks / "tasks.json",
            lines=text,
            output=looks / name,
            corrects=None if first is None else looks / first,
        )
    )


@pytest.fixture
def looks(tmp_path: Path) -> Path:
    save_json(dict(moments=[MOMENT], hitters=[HITTER]), tmp_path / "tasks.json")
    for name in FILES[3:]:
        (tmp_path / name).write_text("")
    return tmp_path


def test_offsets_count_from_the_drawn_frame_and_letters_name_the_drawn_player(
    looks: Path,
) -> None:
    letter = letters("H000a", 4)[2]  # what the sheet writes on player 2
    write(looks, "judged.jsonl", "T000 bounce +1.5 0.6", f"H000 {letter} ?")
    write(
        looks,
        "judged-2.jsonl",
        "T000 shot -0.5 0.3 seen larger",
        first="judged.jsonl",
    )
    held = dict(match="m", clip="a", player=2, hand="left")
    (looks / "players.jsonl").write_text(json.dumps(held))
    found = Readings(looks)
    read = found.moments["a", "e1"]
    # The second look counts. The strip shows 7 frames after its 0.
    assert (read["kind"], read["frame"]) == ("shot", shown(task_of(MOMENT)) - 0.5)
    assert read["seen_until"] == shown(task_of(MOMENT)) + 7
    hit = found.hits["a", "e2"]
    assert (hit.player, hit.hand) == (2, "unknown")
    assert found.racket_hand("m", "a", 2) == "left"
    assert found.racket_hand("m", "a", 1) is None


def test_no_tag_is_judged_twice_or_left_out(looks: Path) -> None:
    write(looks, "judged.jsonl", "T000 bounce 0 0.6")
    with pytest.raises(ValueError, match="Judged twice"):
        write(looks, "judged.jsonl", "T000 net 0 0.6")
    with pytest.raises(ValueError, match="without a reason"):
        write(looks, "judged-2.jsonl", "T000 net 0 0.6", first="judged.jsonl")
    (looks / "judged-2.jsonl").write_text("")
    with pytest.raises(ValueError, match="not every task"):
        Readings(looks)


def test_a_contact_has_one_look(looks: Path) -> None:
    again = MOMENT | dict(tag="T001", why="doubtful")
    save_json(dict(moments=[MOMENT, again], hitters=[]), looks / "tasks.json")
    write(looks, "judged.jsonl", "T000 bounce 0 0.6", "T001 bounce 1 0.6")
    (looks / "judged-2.jsonl").write_text("")
    with pytest.raises(ValueError, match="two looks at e1"):
        Readings(looks)


def test_a_player_does_not_change_the_hand_within_a_clip(looks: Path) -> None:
    letter = letters("H000a", 4)[1]
    write(looks, "judged.jsonl", "T000 none", f"H000 {letter} right")
    (looks / "judged-2.jsonl").write_text("")
    held = dict(match="m", clip="a", player=1, hand="left")
    (looks / "players.jsonl").write_text(json.dumps(held))
    with pytest.raises(ValueError, match="both hands"):
        Readings(looks).racket_hand("m", "a", 1)

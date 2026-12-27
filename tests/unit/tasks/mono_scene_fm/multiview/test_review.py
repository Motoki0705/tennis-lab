"""Tiles must show the frame that their number says, and the page must ask the doubts."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.tasks.mono_scene_fm.multiview.page import build, build_items, latest, rank
from src.tasks.mono_scene_fm.multiview.review import View, end_frames, hand_centres
from src.tasks.mono_scene_fm.multiview.sheets import (
    Image,
    Layout,
    crop,
    follow_ball,
    read_frames,
    save,
    sheet,
)
from src.utils.io import load_json, save_json, write_jsonl


def test_crop_outside_of_the_image_keeps_the_ball_in_the_middle() -> None:
    image: Image = np.full((100, 200, 3), 50, np.uint8)
    image[0:3, 0:3] = 255  # the ball in the corner
    tile = crop(image, np.array([1.0, 1.0]), Layout(side=40, tile=40))
    assert tile.shape == (40, 40, 3)
    assert (tile[:19] == 0).all() and (tile[:, :19] == 0).all()
    assert (tile[19:22, 19:22] == 255).all()
    # Entirely outside: black, not an error and not another part of the image.
    assert not crop(image, np.array([900.0, 900.0]), Layout(40, 40)).any()


def test_saved_layout_maps_a_click_to_the_frame(tmp_path) -> None:
    frames, layout = [3, 5, 8, 13, 21], Layout(side=32, tile=64, cols=3, aspect=0.5)
    images: list[Image] = [np.full((40, 40, 3), 10 * f, np.uint8) for f in frames]
    centres = np.tile([20.0, 20.0], (5, 1))
    picture = sheet(images, centres, [""] * 5, layout)
    meta = save(tmp_path / "s.jpg", picture, frames, layout)
    saved = cv2.imread(str(tmp_path / "s.jpg"))
    assert saved is not None and saved.shape == (
        meta["height"],
        meta["width"],
        3,
    )
    for i, frame in enumerate(meta["frames"]):  # the arithmetic of page.html
        row, col = divmod(i, meta["cols"])
        y, x = (row + 0.5) * meta["th"], (col + 0.5) * meta["tw"]
        assert picture[int(y), int(x), 0] == 10 * frame
    with pytest.raises(ValueError):
        sheet(images, centres, [""] * 4, layout)


def test_read_frames_returns_the_numbered_frames_or_fails(tmp_path) -> None:
    path = tmp_path / "v.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 30, (32, 32))
    for i in range(6):
        writer.write(np.full((32, 32, 3), 40 * i, np.uint8))
    writer.release()
    found = read_frames(path, [4, 1, 4])
    assert {f: round(float(i.mean()) / 40) for f, i in found.items()} == {1: 1, 4: 4}
    with pytest.raises(ValueError, match="missing frame 6"):
        read_frames(path, [2, 6])


def test_gaps_are_filled_and_an_unseen_ball_is_an_error() -> None:
    uv = np.array([[np.nan] * 2, [0, 10], [np.nan] * 2, [4, 30], [np.nan] * 2])
    assert follow_ball(uv).tolist() == [[0, 10], [0, 10], [2, 20], [4, 30], [4, 30]]
    with pytest.raises(ValueError):
        follow_ball(np.full((3, 2), np.nan))


def test_hand_is_below_the_first_ball_and_slower_further_back() -> None:
    uv = np.full((40, 2), np.nan)
    uv[20:] = np.stack([np.full(20, 100.0), 500 - 10.0 * np.arange(20)], 1)
    view = View("cam1", 200.0, uv, np.arange(40))
    y = hand_centres(view, range(14, 24))[:, 1]
    steps = -np.diff(y)
    assert steps[6:] == pytest.approx([10, 10, 10])  # the seen ball itself
    assert (steps[:6] > 0).all() and (np.diff(steps[:6]) > 0).all()


def test_end_frames_stay_in_the_clip() -> None:
    assert end_frames(2, 300)[0] == 0
    assert end_frames(100, 120)[-1] == 116
    assert set(range(96, 107)) <= set(end_frames(100, 120))


def answer(kind="release", ai=50, calculated=50, conf=2, verdict="frame", key="a-b-0"):
    return dict(
        key=key,
        kind=kind,
        ai=ai,
        calculated=calculated,
        conf=conf,
        verdict=verdict,
        reason="",
    )


@pytest.mark.parametrize(
    ("row", "hidden", "expected"),
    [
        (answer(), False, 2),
        (answer(ai=51), False, 2),
        (answer(conf=1), False, 1),
        (answer(ai=52), False, 0),  # sure, but the calculation disagrees
        (answer(calculated=None), False, 0),  # only one source
        (answer(conf=1), True, 0),
        (answer(ai=None, verdict="before_clip", calculated=0, conf=1), False, 0),
        (answer(ai=None, verdict="before_clip", calculated=0), False, 2),
        (answer("end"), False, 2),
        (answer("end", ai=51), False, 0),
        (answer("end", conf=1), False, 0),
        (answer("end", ai=None, verdict="cannot_tell", conf=0), False, 0),
    ],
)
def test_doubtful_answers_come_first(row, hidden, expected) -> None:
    assert rank(row, hidden) == expected


def test_last_answer_counts_and_a_guess_without_a_frame_is_refused() -> None:
    rows = [answer(ai=50), answer(ai=48)]
    assert latest(rows, "release")["a-b-0"]["ai"] == 48
    for bad in (answer(ai=None), answer(verdict="cannot_tell"), answer("end")):
        with pytest.raises(ValueError):
            latest([bad], "release")


@pytest.fixture
def inputs(tmp_path):
    """Three points: a settled one, a doubtful end, and an end the lead decided."""
    proposal, answers, sheets = (
        tmp_path / n for n in ("proposal", "answers", "sheets")
    )
    keys = [f"v-c-{i}" for i in range(3)]
    points = [
        dict(clip="v/c", point=i, serve_id=f"e{i}", serve_frame=90) for i in range(3)
    ]
    save_json(points, proposal / "points.json")
    save_json({}, proposal / "manifest.json")
    review = [dict(kind="end", clip="v/c", point=i) for i in (1, 2)]
    save_json(review, proposal / "review.json")
    write_jsonl(answers / "release.jsonl", [answer(key=k) for k in keys])
    write_jsonl(answers / "end.jsonl", [answer("end", key=k) for k in keys])
    save_json({keys[2]: "decided"}, answers / "decided.json")
    save_json({keys[1]: [dict(label="in", frame=70)]}, answers / "choices.json")
    for key in keys:
        made = {}
        for name, frames in {
            "near": [49, 50],
            "bounce": [49, 50],
            "court": [9],
        }.items():
            layout, path = Layout(8, 16), sheets / f"{key}-{name}.jpg"
            path.parent.mkdir(exist_ok=True)
            images: list[Image] = [np.zeros((8, 8, 3), np.uint8)] * len(frames)
            picture = sheet(
                images, np.full((len(frames), 2), 4.0), [""] * len(frames), layout
            )
            made[name] = dict(
                file=path.name, camera="cam1", **save(path, picture, frames, layout)
            )
        save_json(dict(key=key, sheets=made), sheets / f"{key}.json")
    return proposal, answers, sheets, tmp_path / "out"


def test_page_asks_every_toss_and_only_the_open_ends(inputs) -> None:
    build(*inputs)
    output = inputs[-1]
    document = load_json(output / "items.json")
    assert [i["task_id"] for i in document["items"]] == [
        "E028-E001",
        "E028-T000",
        "E028-T001",
        "E028-T002",
    ]
    end = document["items"][0]
    assert end["choices"] == [dict(label="in", frame=70)]
    used = {s["file"] for i in document["items"] for s in i["sheets"]}
    assert used == {str(p.relative_to(output)) for p in (output / "img").iterdir()}
    assert (output / "index.html").exists()
    with pytest.raises(FileExistsError):
        build(*inputs)


def test_page_refuses_incomplete_or_wrong_material(inputs) -> None:
    proposal, answers, sheets, output = inputs
    cv2.imwrite(str(sheets / "v-c-1-court.jpg"), np.zeros((5, 5, 3), np.uint8))
    with pytest.raises(ValueError, match="different size"):
        build(proposal, answers, sheets, output)
    write_jsonl(answers / "release.jsonl", [answer(key="v-c-0")])
    with pytest.raises(ValueError, match="every point"):
        build(proposal, answers, sheets, output / "2")


def test_proposal_without_a_picture_is_refused() -> None:
    point = dict(clip="a/b", point=0, serve_id="e0", serve_frame=90)
    tiles = {"a-b-0": {"near": dict(file="x.jpg", frames=[1, 2])}}
    with pytest.raises(ValueError, match="no picture"):
        build_items([point], [answer()], tiles, {})

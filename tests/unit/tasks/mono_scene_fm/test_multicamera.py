"""The drawing of the review movies: places, colours and the pictures shown."""

from dataclasses import replace
from pathlib import Path

import av
import numpy as np
import pytest

from src.tasks.mono_scene_fm.visualization.multicamera import (
    BALL,
    GUESS,
    HEIGHT,
    INK,
    LEFT,
    MIDDLE,
    RIGHT,
    SPACE,
    WIDTH,
    WINDOW,
    People,
    Track,
    View,
    annotate,
    column,
    cut,
    follow,
    half,
    palette,
    panes,
    pictures,
    render,
)
from src.utils.video.writer import VideoWriter

SIZE = (960, 540)
FRAMES = 6


def view(path: Path, *, windows: int = 2, methods: int = 1, name: str = "cam0") -> View:
    """A tall person at x = 300 whose left arm and leg are at the right."""
    joints = np.zeros((FRAMES, 1, 17, 3))
    joints[..., 0] = 300 + np.where(np.arange(17) % 2, 30, -30)
    joints[..., 1] = 100 + 18 * np.arange(17)
    joints[..., 2] = 0.9
    boxes = np.tile([250.0, 90, 350, 410], (FRAMES, 1, 1))
    people = People(boxes, joints, np.ones((FRAMES, 1), bool))
    missing = np.full((FRAMES, 2), np.nan)
    return View(
        name,
        path,
        SIZE,
        np.array([0, 0, 1, 3, 4, 4]),
        (people,) * methods,
        missing,
        np.full((FRAMES, 1, 17, 2), np.nan),
        missing,
        (Track(np.full((FRAMES, 2), 250.0), 400.0),) * windows,
        ("near A", "near B", "far A", "far B")[:windows],
        np.arange(FRAMES) == 1,
    )


@pytest.fixture
def video(tmp_path: Path) -> Path:
    """Frame n is grey of the level 40 n."""
    path = tmp_path / "in.mp4"
    with VideoWriter(path) as writer:
        for n in range(6):
            writer.write_frame(np.full((SIZE[1], SIZE[0], 3), 40 * n, np.uint8))
    return path


def test_drawn_points_lie_on_the_picture() -> None:
    """The same scene point in the whole picture and in a window."""
    picture: np.ndarray = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    picture[200:204, 300:304] = 255
    centre = np.array([[301.5, 201.5]])
    window = cut(picture, Track(np.array([[320.0, 210.0]]), 100.0), 0)
    whole = panes(picture, view(Path("none"), windows=0), 0, "")[0]
    for pane in (window, whole):
        y, x = np.nonzero(pane.image[..., 0] > 127)
        point = pane.points(centre)[0]
        assert point is not None
        np.testing.assert_allclose(np.array(point) / 16, [x.mean(), y.mean()], atol=0.3)


def test_missing_points_are_not_drawn() -> None:
    pane = cut(np.zeros((9, 9, 3), np.uint8), Track(np.zeros((1, 2)), 9.0), 0)
    points = pane.points(np.array([[np.nan, 1.0], [1.0, 1.0]]))
    assert points[0] is None and points[1] is not None
    before = pane.image.copy()
    pane.line(points[0], points[1], LEFT, 2)
    np.testing.assert_array_equal(pane.image, before)


def test_left_and_right_have_their_colours() -> None:
    assert [half(5, 7), half(6, 8), half(5, 6), half(0, 1), half(0, 0)] == [
        1,
        2,
        0,
        1,
        0,
    ]
    shown = view(Path("none"))
    parts = panes(np.zeros((SIZE[1], SIZE[0], 3), np.uint8), shown, 0, "")
    for i, pane in enumerate(parts):
        annotate(pane, shown, 0, large=i > 0)
    image = parts[1].image
    assert (image[:, 205:] == LEFT).all(-1).any()
    assert not (image[:, 205:] == RIGHT).all(-1).any()
    assert (image[:, :195] == RIGHT).all(-1).any()
    assert column(parts).shape == (HEIGHT + WINDOW, WIDTH, 3)


def test_four_windows_share_the_column_of_two() -> None:
    """The player stays as tall, and every window shows the middle of its track."""
    picture: np.ndarray = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    picture[200:300, 245:255] = 255
    for windows in (2, 4):
        parts = panes(picture, view(Path("none"), windows=windows), 0, "")
        assert column(parts).shape == (HEIGHT + WINDOW, WIDTH, 3)
        for pane in parts[1:]:
            assert pane.image.shape == (WINDOW, WIDTH // windows, 3)
            y, x = np.nonzero(pane.image[20:, :, 0] > 127)
            assert np.ptp(y) == pytest.approx(100 * WINDOW / 400, abs=2)
            assert x.mean() == pytest.approx(WIDTH / windows / 2, abs=1)


def test_a_player_who_is_never_seen_keeps_the_place_of_the_window() -> None:
    assert follow(np.zeros((FRAMES, 4)), np.zeros(FRAMES, bool)) is None
    shown = view(Path("none"), windows=4)
    shown = replace(shown, windows=(*shown.windows[:3], None))
    grey: np.ndarray = np.full((SIZE[1], SIZE[0], 3), 90, np.uint8)
    parts = panes(grey, shown, 0, "")
    for i, pane in enumerate(parts):
        annotate(pane, shown, 0, large=i > 0)
    assert (parts[4].image[20:] == INK).all() and (parts[3].image[20:] != INK).any()
    assert column(parts).shape == (HEIGHT + WINDOW, WIDTH, 3)


def test_a_ball_that_nobody_saw_has_its_own_colour() -> None:
    shown = view(Path("none"))
    shown.ball[:] = 250.0
    for k, (there, absent) in enumerate(((BALL, GUESS), (GUESS, BALL))):
        pane = panes(np.zeros((SIZE[1], SIZE[0], 3), np.uint8), shown, k, "")[1]
        annotate(pane, shown, k, large=True)
        assert (pane.image == there).all(-1).any()
        assert not (pane.image == absent).all(-1).any()


def test_two_methods_that_agree_are_both_visible() -> None:
    first, second = palette(0, 2), palette(1, 2)
    assert len({first[1], second[1], first[2], second[2], MIDDLE}) == 5
    shown = view(Path("none"), methods=2)
    shown.space_joints[:] = shown.people[0].joints[..., :2]
    parts = panes(np.zeros((SIZE[1], SIZE[0], 3), np.uint8), shown, 0, "")
    for i, pane in enumerate(parts):
        annotate(pane, shown, 0, large=i > 0)
        for color in (first[1], second[1]):
            assert (pane.image == color).all(-1).any()
        assert not (pane.image == SPACE).all(-1).any()


def test_pictures_are_those_asked_for(video: Path) -> None:
    levels = [round(float(p.mean()) / 40) for p in pictures(view(video))]
    assert levels == [0, 0, 1, 3, 4, 4]


def test_a_short_video_is_an_error(video: Path) -> None:
    asked = view(video)
    asked.frames[-1] = 9
    with pytest.raises(ValueError, match="ends before"):
        list(pictures(asked))


@pytest.mark.parametrize("cameras", [3, 4])
def test_movies_have_every_camera_and_frame(
    video: Path, tmp_path: Path, cameras: int
) -> None:
    views = [view(video, name=f"cam{v}") for v in range(cameras)]
    marked, plain = tmp_path / "v/a.mp4", tmp_path / "v/a-raw.mp4"
    render("clip", views, marked, plain, limit=300_000)
    shown = {}
    for path in (marked, plain):
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            assert stream.codec_context.name == "h264"
            assert stream.pix_fmt == "yuv420p" and stream.average_rate == 30
            images = [
                f.to_ndarray(format="rgb24").astype(int)
                for f in container.decode(stream)
            ]
        # The index comes first, so that the browser can start at once.
        head = path.read_bytes()
        assert head.index(b"moov") < head.index(b"mdat")
        assert len(images) == FRAMES
        assert images[0].shape == (HEIGHT + WINDOW, cameras * WIDTH, 3)
        shown[path] = images
    for a, b in zip(shown[marked], shown[plain], strict=True):
        for v in range(cameras):
            part = np.abs(a - b)[:, v * WIDTH : (v + 1) * WIDTH]
            assert (part.max(-1) > 60).any()  # the drawings
            assert np.median(part) < 3  # on the same picture

"""One movie of all cameras at the same time, for people who check the detections.

Every camera has a column: the whole picture above, and below it one window per player
that follows them. The windows of a camera share the width of its column, so that four
players are drawn as tall as two. Everything is drawn at the instant of the picture
shown. Any number of cameras, players and detection methods works. With one method,
colours tell left from right. With more, colours tell the methods apart and the right
half is paler. The first method is the widest, so that it stays visible under the
others, and the 3D is left out.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TypeAlias

import av
import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d

from src.utils.schema.player import COCO17_SKELETON

Color: TypeAlias = tuple[int, int, int]
Image: TypeAlias = NDArray[np.uint8]
Array: TypeAlias = NDArray[np.float64]
Point: TypeAlias = tuple[int, int]

FPS = 30
LEFT, RIGHT, MIDDLE = (0x35, 0xA7, 0xFF), (0xFF, 0x8A, 0x1F), (255, 255, 255)
BALL, GUESS, SPACE = (0xE6, 0xFF, 0x3A), (0x3D, 0xE0, 0xFF), (0xFF, 0x3D, 0xF0)
METHODS: tuple[Color, ...] = ((0x3D, 0xFF, 0xA2), (0xFF, 0x5A, 0x5A))
INK = (16, 18, 22)
# A joint below SURE is drawn faintly, and below SHOWN not at all.
SHOWN, SURE, FAINT = 0.15, 0.5, 0.35
TRAIL = 8  # movie frames of the 3D ball
WIDTH, HEIGHT, WINDOW = 640, 360, 320  # of a column, its whole picture, its windows
MARGIN = 2.0  # window height over the height of the player
SMOOTH = 10.0  # movie frames
THREADS = 2  # of every decoder and encoder
SHIFT = 4  # fractional bits of the drawn coordinates
FAR = 1 << 24  # a line beyond this is cut
LEGIBLE = 40  # movie pixels: a smaller person gets a box without a skeleton
FONT, FONT_SCALE = cv2.FONT_HERSHEY_SIMPLEX, 0.4


@dataclass(frozen=True)
class People:
    """2D detections of one method in pixels of the picture. Persons may be absent."""

    boxes: Array  # [frame, person, 4] corners
    joints: Array  # [frame, person, 17, 3] with the confidence
    seen: NDArray[np.bool_]  # [frame, person]


@dataclass(frozen=True)
class Track:
    """A window that follows one player."""

    centre: Array  # [frame, 2]
    height: float  # picture pixels. The width follows from the shape of the window.


@dataclass(frozen=True)
class View:
    """What one camera shows in every movie frame. NaN is missing."""

    camera: str
    video: Path
    size: tuple[int, int]
    frames: NDArray[np.int64]  # picture of the video, never decreasing
    people: tuple[People, ...]  # one per method
    ball: Array  # [frame, 2] detected
    space_joints: Array  # [frame, person, 17, 2] projected from 3D
    space_ball: Array  # [frame, 2] projected from 3D
    windows: tuple[Track | None, ...]  # None: this view never shows the player
    names: tuple[str, ...]  # of the players, in ASCII: near A
    guessed: NDArray[np.bool_]  # [frame] the 2D ball was filled in, not seen


@dataclass(frozen=True)
class Pane:
    """A part of the picture in its place on the movie."""

    image: Image
    scale: float
    origin: Array  # of the part, in picture pixels

    def points(self, uv: Array) -> list[Point | None]:
        """Picture pixels [N, 2] in the fixed-point movie pixels of OpenCV."""
        moved = ((uv - self.origin + 0.5) * self.scale - 0.5) * (1 << SHIFT)
        known = np.isfinite(moved).all(1)
        whole = np.rint(np.where(known[:, None], moved, 0)).clip(-FAR, FAR)
        pairs: list[Point] = [(x, y) for x, y in whole.astype(int).tolist()]
        return [p if ok else None for p, ok in zip(pairs, known.tolist(), strict=True)]

    def line(self, a: Point | None, b: Point | None, color: Color, width: int) -> None:
        if a is not None and b is not None:
            cv2.line(self.image, a, b, color, width, cv2.LINE_AA, SHIFT)

    def dot(
        self, at: Point | None, radius: float, color: Color, width: int = -1
    ) -> None:
        if at is not None:
            r = round(radius * (1 << SHIFT))
            cv2.circle(self.image, at, r, color, width, cv2.LINE_AA, SHIFT)

    def legible(self, y: Array) -> bool:
        known = y[np.isfinite(y)]
        return known.size > 0 and float(np.ptp(known)) * self.scale >= LEGIBLE


def follow(boxes: Array, seen: NDArray[np.bool_]) -> Track | None:
    """A steady window around the boxes [frame, 4] of one player."""
    known = np.flatnonzero(seen)
    if not len(known):
        return None
    centre = (boxes[known, :2] + boxes[known, 2:]) / 2
    time = np.arange(len(boxes))
    path = np.stack([np.interp(time, known, c) for c in centre.T], -1)
    height = np.percentile(boxes[known, 3] - boxes[known, 1], 90)
    smooth = gaussian_filter1d(path, SMOOTH, axis=0, mode="nearest")
    return Track(smooth, float(MARGIN * height))


def half(a: int, b: int) -> int:
    """0 on the middle line of the body, 1 on its left and 2 on its right."""
    sides = {(2 - j % 2) if j else 0 for j in (a, b)} - {0}
    return sides.pop() if len(sides) == 1 else 0


def palette(method: int, methods: int) -> tuple[Color, Color, Color]:
    """Colours of the middle, the left and the right."""
    if methods == 1:
        return MIDDLE, LEFT, RIGHT
    color = METHODS[method]
    r, g, b = ((c + 255) // 2 for c in color)
    return color, color, (r, g, b)


def outline(pane: Pane, box: Array, color: Color, dashed: bool) -> None:
    x0, y0, x1, y1 = box
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
    pieces = []
    for a, b in zip(corners[:-1], corners[1:], strict=True):
        count = max(1, round(float(np.abs(b - a).sum()) * pane.scale / 10))
        ends = np.arange(count)[:, None] / count + (0, 0.5 / count)
        ends = ends if dashed else np.array([[0.0, 1.0]])
        pieces.append(a + ends.reshape(-1, 1) * (b - a))
    points = pane.points(np.concatenate(pieces))
    for start, stop in zip(points[::2], points[1::2], strict=True):
        pane.line(start, stop, color, 1)


def skeleton(
    pane: Pane, joints: Array, colors: tuple[Color, Color, Color], width: int
) -> None:
    points = pane.points(joints[:, :2])
    level = [int(x >= SHOWN) + int(x >= SURE) for x in joints[:, 2].tolist()]

    def draw(target: Pane, wanted: int) -> None:
        for a, b in COCO17_SKELETON:
            if min(level[a], level[b]) == wanted:
                target.line(points[a], points[b], colors[half(a, b)], width)
        for j, point in enumerate(points):
            if level[j] == wanted:
                target.dot(point, width / 2 + 0.5, colors[half(j, j)])

    if 1 in level:
        faint = Pane(pane.image.copy(), pane.scale, pane.origin)
        draw(faint, 1)
        cv2.addWeighted(faint.image, FAINT, pane.image, 1 - FAINT, 0, pane.image)
    draw(pane, 2)


def annotate(pane: Pane, view: View, k: int, *, large: bool) -> None:
    methods = len(view.people)
    single = methods == 1
    for m, people in enumerate(view.people):
        colors = palette(m, methods)
        width = 3 if large else 2
        if not single:
            width += -1 + (4 if large else 2) * (methods - 1 - m)
        for p in np.flatnonzero(people.seen[k]).tolist():
            box = people.boxes[k, p]
            far = single and view.names[p].startswith("far")
            outline(pane, box, MIDDLE if single else colors[0], far)
            if pane.legible(box[1::2]):
                skeleton(pane, people.joints[k, p], colors, width)
            corner = pane.points(box[None, :2])[0]
            if corner and single and not large and len(view.names) > 2:
                x, y = (c >> SHIFT for c in corner)  # the letter within the side
                write(pane.image, view.names[p][-1], (x, y - 3))
    for joints in view.space_joints[k] if single else ():
        if not pane.legible(joints[:, 1]):
            continue
        points = pane.points(joints)
        for a, b in COCO17_SKELETON:
            pane.line(points[a], points[b], SPACE, 1)
        for point in points if large else ():
            pane.dot(point, 1.5, SPACE)
    if single:
        trail = pane.points(view.space_ball[max(0, k - TRAIL) : k + 1])
        for start, stop in zip(trail[:-1], trail[1:], strict=True):
            pane.line(start, stop, SPACE, 1)
        pane.dot(trail[-1], 2, SPACE)
    ball = GUESS if view.guessed[k] else BALL
    pane.dot(pane.points(view.ball[k : k + 1])[0], 8 if large else 6, ball, 1)


def write(image: Image, text: str, at: Point) -> None:
    cv2.putText(image, text, at, FONT, FONT_SCALE, MIDDLE, 1, cv2.LINE_AA)


def caption(image: Image, text: str) -> None:
    (length, _), _ = cv2.getTextSize(text, FONT, FONT_SCALE, 1)
    image[:18, : length + 12] = INK
    write(image, text, (6, 13))


def cut(picture: Image, track: Track, k: int, width: int = WINDOW) -> Pane:
    scale = WINDOW / track.height
    origin = track.centre[k] - np.array([width, WINDOW]) / scale / 2
    # Pixel centres: window x shows picture (x + 0.5) / scale - 0.5 + origin.
    offset = 0.5 / scale - 0.5 + origin
    matrix = np.array([[1 / scale, 0, offset[0]], [0, 1 / scale, offset[1]]])
    image = cv2.warpAffine(
        picture,
        matrix,
        (width, WINDOW),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=INK,
    )
    return Pane(np.asarray(image, np.uint8), scale, origin)


def widths(windows: int) -> list[int]:
    """Whole pixels that fill the column."""
    edges = np.rint(np.linspace(0, WIDTH, windows + 1)).astype(int)
    result: list[int] = np.diff(edges).tolist()
    return result


def panes(picture: Image, view: View, k: int, title: str) -> list[Pane]:
    """The whole picture and the windows, without drawings."""
    whole = cv2.resize(picture, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    result = [Pane(np.asarray(whole, np.uint8), WIDTH / view.size[0], np.zeros(2))]
    caption(result[0].image, title)
    shapes = zip(view.windows, view.names, widths(len(view.windows)), strict=True)
    for track, name, width in shapes:
        if track is None:
            empty: Image = np.full((WINDOW, width, 3), INK, np.uint8)
            result.append(Pane(empty, 1, np.full(2, np.nan)))  # takes no drawing
            name = f"{name}: never seen"
        else:
            result.append(cut(picture, track, k, width))
        caption(result[-1].image, name)
    return result


def column(parts: Sequence[Pane]) -> Image:
    main, *windows = (p.image for p in parts)
    if not windows:
        return main
    row = np.concatenate(windows, 1)
    for edge in np.cumsum([w.shape[1] for w in windows])[:-1].tolist():
        row[:, edge - 1 : edge + 1] = INK
    row[:2] = INK
    return np.concatenate([main, row])


def pictures(view: View) -> Iterator[Image]:
    """The picture of every movie frame. A picture may repeat."""
    if (np.diff(view.frames) < 0).any() or view.frames[0] < 0:
        raise ValueError("Pictures must be shown in order")
    k = 0
    with av.open(str(view.video)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = THREADS
        for index, frame in enumerate(container.decode(stream)):
            if (frame.width, frame.height) != view.size:
                raise ValueError(f"Unexpected picture size: {view.video}")
            if index != view.frames[k]:
                continue
            image = np.asarray(frame.to_ndarray(format="rgb24"), np.uint8)
            while k < len(view.frames) and view.frames[k] == index:
                yield image
                k += 1
            if k == len(view.frames):
                return
    raise ValueError(f"{view.video} ends before movie frame {k}")


class Movie:
    """H.264 for the browser. ``limit`` bytes bound the bit rate, not the quality."""

    def __init__(self, path: Path, frames: int, limit: int, quality: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        rate = int(limit * 8 * FPS / frames)
        self.options = dict(
            crf=str(quality),
            preset="faster",
            maxrate=str(rate),
            bufsize=str(4 * rate),
            g=str(4 * FPS),
            threads=str(THREADS),
        )
        self.path, self.frames, self.count = path, frames, 0
        self.container = av.open(
            str(path), "w", options={"movflags": "+faststart"}, format="mp4"
        )
        self.stream = self.container.add_stream("libx264", rate=Fraction(FPS))

    def write(self, image: Image) -> None:
        if self.count == 0:
            self.stream.height, self.stream.width = image.shape[:2]
            self.stream.pix_fmt = "yuv420p"
            self.stream.options = self.options
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
        self.container.mux(self.stream.encode(frame))
        self.count += 1

    def close(self) -> None:
        if self.count != self.frames:
            raise ValueError(f"{self.path}: {self.count} of {self.frames} frames")
        self.container.mux(self.stream.encode())
        self.container.close()


def render(
    title: str,
    views: Sequence[View],
    marked: Path,
    plain: Path | None,
    *,
    limit: int,
    quality: int = 25,
) -> None:
    """``marked`` has everything drawn on it, ``plain`` the same picture without."""
    frames = len(views[0].frames)
    if any(len(v.frames) != frames for v in views):
        raise ValueError("Views of different lengths")
    marks = Movie(marked, frames, limit, quality)
    bare = None if plain is None else Movie(plain, frames, limit, quality)
    streams = [pictures(v) for v in views]
    for k in range(frames):
        parts = [
            panes(next(stream), v, k, f"{title}  {v.camera}")
            for stream, v in zip(streams, views, strict=True)
        ]
        if bare is not None:
            bare.write(np.concatenate([column(p) for p in parts], 1))
        for own, view in zip(parts, views, strict=True):
            for i, pane in enumerate(own):
                annotate(pane, view, k, large=i > 0)
        marks.write(np.concatenate([column(p) for p in parts], 1))
    for movie in (marks, bare):
        if movie is not None:
            movie.close()

"""Render a full camera frame, native-pixel detail and event lanes as an MP4."""

from __future__ import annotations

import sys
from bisect import bisect_left
from collections.abc import Generator, Sequence
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TypeAlias

import av
import cv2
import numpy as np
from numpy.typing import NDArray

from src.tasks.base.annotation.media import encode_video
from src.tennis_scene.ball_positions import REPORTED_VISIBILITY, BallPositionFrame
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.human_annotation.imaging import letterbox_frame

from . import ClipAnnotation, group_events

MAX_VIDEO_BYTES = 12 * 1024**2
_CRFS = (23, 29, 35)
_PALETTE = (  # Okabe–Ito colors in BGR order.
    (66, 228, 240),
    (233, 180, 86),
    (0, 159, 230),
    (167, 121, 204),
    (115, 158, 0),
    (0, 94, 213),
    (235, 235, 235),
    (178, 114, 0),
)
_BACKGROUND = (21, 20, 18)
_TEXT = (242, 239, 231)
_MUTED = (172, 166, 157)
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_MARGIN = 16
_IMAGE_TOP = 44
_OVERVIEW_SIZE = (800, 450)
_ZOOM_X = 832
_ZOOM_SIZE = (432, 450)
_ZOOM = 4.0
_POSITION_X, _POSITION_SIZE = 244, (82, 38)
_TRACK_LEFT, _TRACK_RIGHT, _DETAIL_X = 348, 802, 826
_ROWS_TOP = 542

Image: TypeAlias = NDArray[np.uint8]
Point: TypeAlias = NDArray[np.float64]


def _text(
    image: Image,
    label: str,
    origin: tuple[int, int],
    *,
    color: tuple[int, int, int] = _TEXT,
    scale: float = 0.55,
    max_width: int | None = None,
) -> None:
    if max_width is not None:
        width = cv2.getTextSize(label, _FONT, scale, 1)[0][0]
        if width > max_width:
            scale *= max_width / width
    cv2.putText(image, label, origin, _FONT, scale, color, 1, cv2.LINE_AA)


def _marker(
    image: Image,
    point: Point | tuple[int, int],
    index: int,
    *,
    outline: bool,
    scale: float = 1.0,
    legend: bool = False,
) -> None:
    x, y = round(point[0]), round(point[1])
    color = (0, 0, 0) if outline else _PALETTE[index % len(_PALETTE)]
    thickness = 5 if outline else 2
    shape = (index + index // 4) % 4
    radius = 7 if legend else round((5, 12, 16, 30)[index % 4] * scale)
    if shape == 0:
        cv2.circle(image, (x, y), radius, color, thickness, cv2.LINE_AA)
        return
    vertices = (
        ((0, -1), (1, 0), (0, 1), (-1, 0)),
        ((-1, -1), (1, -1), (1, 1), (-1, 1)),
        ((-0.5, -0.87), (0.5, -0.87), (1, 0), (0.5, 0.87), (-0.5, 0.87), (-1, 0)),
    )[shape - 1]
    contour = np.rint(np.array(vertices) * radius + (x, y)).astype(np.int32)
    cv2.polylines(image, [contour], True, color, thickness, cv2.LINE_AA)


def _overlay_markers(
    image: Image,
    points: Sequence[tuple[int, Point | tuple[int, int]]],
    *,
    scale: float = 1.0,
    legend: bool = False,
) -> None:
    # Paint every outline before the colored strokes. Larger markers yield to smaller ones.
    ordered = sorted(points, key=lambda item: item[0] % 4, reverse=True)
    for outline in (True, False):
        for index, point in ordered:
            _marker(image, point, index, outline=outline, scale=scale, legend=legend)


def _native_crop(
    image: Image,
    center: Point,
    zoom: float,
    size: tuple[int, int],
) -> tuple[Image, Point]:
    offset = (np.asarray(size) - 1) * 0.5 - center * zoom
    transform = np.array([[zoom, 0, offset[0]], [0, zoom, offset[1]]])
    return cv2.warpAffine(image, transform, size, flags=cv2.INTER_NEAREST), offset


def _zoom_view(image: Image, points: list[tuple[int, Point]]) -> tuple[Image, str]:
    width, height = _ZOOM_SIZE
    if not points:
        return np.zeros(
            (height, width, 3), dtype=np.uint8
        ), "Ball detail / no positions"
    coords = np.array([point for _, point in points])
    low, high = coords.min(axis=0), coords.max(axis=0)
    # Keep the complete outlines inside the crop, even for large disagreements.
    zoom = min(
        _ZOOM, float(np.min((np.asarray(_ZOOM_SIZE) - 72) / np.maximum(high - low, 1)))
    )
    tile_height = height // ((len(points) + 1) // 2)
    if zoom < 1 and tile_height >= 48:
        panel: Image = np.zeros((height, width, 3), dtype=np.uint8)
        tile_size = (width // 2 - 2, tile_height - 2)
        for slot, (index, point) in enumerate(points):
            tile, offset = _native_crop(image, point, _ZOOM, tile_size)
            _overlay_markers(tile, [(index, point * _ZOOM + offset)], scale=0.5)
            _text(tile, str(index + 1), (6, 18))
            x, y = (slot % 2) * (width // 2), (slot // 2) * tile_height
            panel[y : y + tile_size[1], x : x + tile_size[0]] = tile
        return panel, f"Ball detail / {_ZOOM:g}x per position"
    panel, offset = _native_crop(image, (low + high) * 0.5, zoom, _ZOOM_SIZE)
    _overlay_markers(panel, [(index, point * zoom + offset) for index, point in points])
    return panel, f"Ball detail / {zoom:.1f}x"


def _position_label(row: BallPositionFrame, outside: bool, reported: str) -> str:
    reasons = [row.state]
    if outside:
        reasons.insert(0, "outside_image")
    if row.occlusion == "occluded":
        reasons.append("occluded")
    if (
        reported in {"not_visible", "out_of_frame", "unverified"}
        and reported != row.state
    ):
        reasons.append(reported)
    return " / ".join(reasons)


@dataclass(frozen=True)
class _Lane:
    name: str
    uv: Point
    usable: NDArray[np.bool_]
    states: tuple[str, ...]
    event_frames: tuple[int, ...]
    event_labels: dict[int, tuple[str, ...]]

    @classmethod
    def from_source(
        cls, source: ClipAnnotation, camera: str, camera_index: int
    ) -> _Lane:
        observations = source.positions.observations
        rejection = observations.rejection[camera_index]
        states = tuple(
            _position_label(row, code == 1, REPORTED_VISIBILITY[visibility])
            for row, code, visibility in zip(
                source.positions.document.cameras[camera].frames,
                rejection,
                observations.reported_visibility[camera_index],
                strict=True,
            )
        )
        labels = {
            frame: tuple(
                f"{event.kind} / {event.subtype}  @ {frame}" for event in events
            )
            for frame, events in group_events(source.events.events).items()
        }
        return cls(
            source.name,
            observations.uv_px[camera_index],
            rejection == 0,
            states,
            tuple(labels),
            labels,
        )

    def closest_event(self, frame: int) -> int | None:
        right = bisect_left(self.event_frames, frame)
        candidates = self.event_frames[max(0, right - 1) : right + 1]
        return min(candidates, key=lambda value: abs(value - frame), default=None)


class FrameRenderer:
    width = 1280

    def __init__(
        self, clip: ClipManifest, camera: str, sources: Sequence[ClipAnnotation]
    ) -> None:
        self.last_frame: int = clip.num_frames - 1
        self.lanes = tuple(
            _Lane.from_source(source, camera, clip.camera_index(camera))
            for source in sources
        )
        max_labels = max(
            (len(labels) for row in self.lanes for labels in row.event_labels.values()),
            default=1,
        )
        self.row_height = max(42, 12 + 18 * max_labels)
        self.height = _ROWS_TOP + self.row_height * len(self.lanes) + 12
        self.background: Image = np.empty((self.height, self.width, 3), dtype=np.uint8)
        self.background[:] = _BACKGROUND
        _text(self.background, f"{clip.clip_name} / {camera}", (_MARGIN, 28), scale=0.8)
        _text(self.background, "Annotations", (_MARGIN, 525), color=_MUTED)
        _text(self.background, f"Ball {_ZOOM:g}x", (_POSITION_X, 525), color=_MUTED)
        _text(self.background, "0", (_TRACK_LEFT, 525), color=_MUTED)
        _text(self.background, "Event timeline", (450, 525), color=_MUTED)
        _text(
            self.background,
            str(self.last_frame),
            (_TRACK_RIGHT - 44, 525),
            color=_MUTED,
        )
        _text(self.background, "Closest event", (_DETAIL_X, 525), color=_MUTED)
        for index, lane in enumerate(self.lanes):
            y = _ROWS_TOP + index * self.row_height
            _overlay_markers(self.background, [(index, (26, y + 12))], legend=True)
            _text(
                self.background,
                f"{index + 1}. {lane.name}",
                (45, y + 16),
                max_width=_POSITION_X - 55,
            )
            cv2.line(
                self.background,
                (_TRACK_LEFT, y + 17),
                (_TRACK_RIGHT, y + 17),
                (85, 82, 77),
                1,
            )
            for frame in lane.event_frames:
                x = self._frame_x(frame)
                cv2.line(
                    self.background,
                    (x, y + 10),
                    (x, y + 24),
                    _PALETTE[index % len(_PALETTE)],
                    2,
                )

    def _frame_x(self, frame: int) -> int:
        width = _TRACK_RIGHT - _TRACK_LEFT
        return _TRACK_LEFT + round(frame * width / max(1, self.last_frame))

    def draw(self, image: Image, frame: int) -> Image:
        canvas = self.background.copy()
        points = [
            (index, lane.uv[frame])
            for index, lane in enumerate(self.lanes)
            if lane.usable[frame]
        ]
        overview, fit = letterbox_frame(image, *_OVERVIEW_SIZE)
        scale = np.array(
            (fit.scaled_width / image.shape[1], fit.scaled_height / image.shape[0])
        )
        _overlay_markers(
            overview,
            [
                (index, (point + 0.5) * scale - 0.5 + (fit.pad_x, fit.pad_y))
                for index, point in points
            ],
            scale=0.55,
        )
        zoom, label = _zoom_view(image, points)
        canvas[
            _IMAGE_TOP : _IMAGE_TOP + _OVERVIEW_SIZE[1],
            _MARGIN : _MARGIN + _OVERVIEW_SIZE[0],
        ] = overview
        canvas[
            _IMAGE_TOP : _IMAGE_TOP + _ZOOM_SIZE[1], _ZOOM_X : _ZOOM_X + _ZOOM_SIZE[0]
        ] = zoom
        _text(canvas, f"Frame {frame} / {self.last_frame}", (514, 28), scale=0.8)
        _text(canvas, label, (_ZOOM_X, 28), scale=0.7)
        for index, lane in enumerate(self.lanes):
            y = _ROWS_TOP + index * self.row_height
            _text(
                canvas,
                lane.states[frame],
                (45, y + 34),
                color=_MUTED,
                scale=0.48,
                max_width=_POSITION_X - 55,
            )
            if lane.usable[frame]:
                point = lane.uv[frame]
                tile, offset = _native_crop(image, point, _ZOOM, _POSITION_SIZE)
                _overlay_markers(tile, [(index, point * _ZOOM + offset)], legend=True)
                width, height = _POSITION_SIZE
                canvas[y : y + height, _POSITION_X : _POSITION_X + width] = tile
                _text(
                    canvas,
                    f"({point[0]:.2f}, {point[1]:.2f}) px",
                    (_TRACK_LEFT, y + 36),
                    color=_MUTED,
                    scale=0.43,
                )
            nearest = lane.closest_event(frame)
            if nearest is None:
                _text(canvas, "No events", (_DETAIL_X, y + 20), color=_MUTED)
                continue
            x = self._frame_x(nearest)
            color = _PALETTE[index % len(_PALETTE)]
            cv2.line(canvas, (x, y + 6), (x, y + 28), color, 4)
            for line, event in enumerate(lane.event_labels[nearest]):
                _text(
                    canvas,
                    event,
                    (_DETAIL_X, y + 19 + 18 * line),
                    color=color,
                    max_width=438,
                )
        cursor = self._frame_x(frame)
        cv2.line(canvas, (cursor, _ROWS_TOP - 5), (cursor, self.height - 14), _TEXT, 1)
        return canvas


def _video_frames(
    clip: ClipManifest,
    camera: str,
    renderer: FrameRenderer,
    rate: Fraction,
) -> Generator[tuple[av.VideoFrame, int, int], None, None]:
    with av.open(str(clip.media_path(camera))) as source:
        if len(source.streams.video) != 1:
            raise ValueError(f"{clip.clip_name}/{camera}: expected one video stream")
        stream = source.streams.video[0]
        stream.codec_context.thread_count = 2
        if (stream.width, stream.height, stream.average_rate) != (
            clip.width,
            clip.height,
            rate,
        ):
            raise ValueError(
                f"{clip.clip_name}/{camera}: video dimensions or FPS disagree with clip metadata"
            )
        count = 0
        for index, frame in enumerate(source.decode(stream)):
            if index >= clip.num_frames or (frame.width, frame.height) != (
                clip.width,
                clip.height,
            ):
                raise ValueError(
                    f"{clip.clip_name}/{camera}: decoded frame {index} disagrees with the clip grid"
                )
            image = renderer.draw(frame.to_ndarray(format="bgr24"), index)
            yield av.VideoFrame.from_ndarray(image, format="bgr24"), index, 1
            count += 1
        if count != clip.num_frames:
            raise ValueError(
                f"{clip.clip_name}/{camera}: decoded {count} of {clip.num_frames} frames"
            )


def encode_camera(
    clip: ClipManifest,
    camera: str,
    sources: Sequence[ClipAnnotation],
    path: Path,
) -> dict[str, str | int]:
    renderer = FrameRenderer(clip, camera, sources)
    rate = Fraction(clip.fps).limit_denominator(1_000_000)
    keyframes = frozenset(range(0, clip.num_frames, max(1, round(rate))))
    for crf in _CRFS:
        with closing(_video_frames(clip, camera, renderer, rate)) as frames:
            encode_video(
                path,
                width=renderer.width,
                height=renderer.height,
                time_base=1 / rate,
                rate=rate,
                frames=frames,
                crf=crf,
                preset="veryfast",
                keyframe_pts=keyframes,
            )
        size = path.stat().st_size
        if size <= MAX_VIDEO_BYTES:
            break
        print(
            f"{clip.clip_name}/{camera}: CRF {crf} produced {size} bytes (12 MiB limit)",
            file=sys.stderr,
        )
    else:
        raise ValueError(
            f"{clip.clip_name}/{camera}: {renderer.width}x{renderer.height} exceeds 12 MiB at CRF {crf}"
        )

    with av.open(str(path)) as output:
        stream = output.streams.video[0]
        if (stream.frames, stream.average_rate, stream.codec.name, stream.pix_fmt) != (
            clip.num_frames,
            rate,
            "h264",
            "yuv420p",
        ):
            raise ValueError(
                f"{clip.clip_name}/{camera}: encoded video disagrees with output format or frame grid"
            )
        return {
            "width": stream.width,
            "height": stream.height,
            "num_frames": stream.frames,
            "fps": str(stream.average_rate),
            "codec": stream.codec.name,
            "pixel_format": stream.pix_fmt,
            "size_bytes": size,
            "crf": crf,
        }

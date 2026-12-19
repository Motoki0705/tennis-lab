"""Balls of the external table tennis and tennis datasets, derived from recorded source fields.

Each row keeps the source's own values (TTA visibility code, TTHQ ball flag and
event names, Ball-YOLO boxes, LATTE-MV visibility); the observations below are
the one mapping from those values. Coordinates are native pixel indices of the
source video (pixel ``i`` is centred at ``i``): every position lies on the
pixel-centre grid ``[0, W-1] x [0, H-1]`` and the reader refuses any other.
As for Meiji 4cam, stored pixels map endpoint to endpoint (``[0, W-1]`` to
``[0, W'-1]``, ``resize_by_endpoints``), so a ball on the last native pixel
centre is on the last stored one, and training normalises by the same
endpoints (``SelectedClip.endpoints``).

- TTA: ``V1`` observed; ``V2`` observed and occluded; ``V3`` occlusion
  estimated; ``V0`` is undocumented with inconsistent coordinates, so it is an
  ``unresolved`` ball without a position.
- TTHQ: flag ``2`` observed; ``1`` occlusion estimated; ``0`` and missing rows
  carry no ball. Hits, bounces, net contacts, rally ends and broadcast
  cut/slow-motion boundaries start a new segment.
- Ball-YOLO: one ``observed`` ball at each box centre. YOLO centres are
  continuous image coordinates (the frame spans ``[0, W]``), so the pixel index
  is ``cx * W - 0.5``: a one-pixel box at the right edge is centred on pixel
  ``W - 1``. Boxes have no identity: only a single box gets the ``ball`` track.
- LATTE-MV: visibility ``1`` is an ``observed`` ball (a pseudo label, see the
  clip's ``label_origin``); ``0`` carries no ball. Positions are integer pixel
  indices.

No source states a reviewed empty frame, so a frame without a ball is never a
negative. Ball-YOLO and LATTE-MV do not state occlusion (``occluded=None``).

Release rows on frames that no clip holds stay in ``source.json``
(``outside_clips``) and are checked like clip rows (``check_outside``): the
values, and for Ball-YOLO each label number against its frame under the video's
corrections, which every clip and outside record of one video must agree on.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from src.tasks.ball_detection.data.datasets.contracts import (
    BallObservation,
    BallYoloClip,
    BallYoloFrame,
    BallYoloOutside,
    Coordinate,
    Event,
    ExternalClip,
    ExternalFrame,
    ExternalFrameRecord,
    ExternalSource,
    LabelShift,
    LatteMvClip,
    LatteMvFrame,
    OutsideRecord,
    PointKind,
    Size,
    TtaClip,
    TtaFrame,
    TthqClip,
    TthqFrame,
    resize_by_endpoints,
)
from src.tasks.ball_detection.data.datasets.integrity import parse_json

TRACK_ID = "ball"
TTHQ_TYPED_EVENTS: dict[str, Event] = {"Hit": "hit", "Bounce": "bounce"}
TTHQ_BREAK_EVENTS = frozenset(
    {"Hit", "Bounce", "Netz", "Begin", "End", "Begin Cut", "End Cut", "Begin SloMo", "End SloMo"}
)
TTHQ_EVENTS = TTHQ_BREAK_EVENTS | {"Frontspin", "Backspin"}
_ROWS: dict[type[ExternalClip], type[ExternalFrame]] = {
    TtaClip: TtaFrame,
    TthqClip: TthqFrame,
    BallYoloClip: BallYoloFrame,
    LatteMvClip: LatteMvFrame,
}


# kind, native position, occluded, reported visibility, track
_Sighting = tuple[PointKind, Coordinate | None, bool | None, int | None, str | None]


def _sightings(row: ExternalFrame, native_size: Size) -> tuple[_Sighting, ...]:
    """The balls a row states, in native pixels of a video of ``native_size``."""
    if isinstance(row, TtaFrame):
        if row.visibility is None:
            return ()
        if row.visibility == "V0":
            return (("unresolved", None, None, None, TRACK_ID),)
        assert row.raw_x is not None and row.raw_y is not None
        xy = (row.raw_x, row.raw_y)
        if row.visibility == "V3":
            return (("occlusion_estimated", xy, True, None, TRACK_ID),)
        return (("observed", xy, row.visibility == "V2", None, TRACK_ID),)
    if isinstance(row, TthqFrame):
        if row.ball_flag in (None, 0):
            return ()
        assert row.raw_x is not None and row.raw_y is not None
        xy = (row.raw_x, row.raw_y)
        if row.ball_flag == 1:
            return (("occlusion_estimated", xy, True, 1, TRACK_ID),)
        return (("observed", xy, False, 2, TRACK_ID),)
    if isinstance(row, BallYoloFrame):
        width, height = native_size
        track = TRACK_ID if len(row.boxes) == 1 else None
        return tuple(
            ("observed", (box.cx * width - 0.5, box.cy * height - 0.5), None, None, track)
            for box in row.boxes
        )
    if isinstance(row, LatteMvFrame):
        if row.visibility == 0:
            return ()
        return (("observed", (float(row.raw_x), float(row.raw_y)), None, 1, TRACK_ID),)
    raise ValueError(f"Unexpected row type {type(row).__name__}")


def external_balls(clip: ExternalClip, row: ExternalFrame) -> tuple[BallObservation, ...]:
    return tuple(
        BallObservation(
            track_id=track_id,
            kind=kind,
            xy_image=None if xy is None else resize_by_endpoints(xy, clip.native_size, clip.image_size),
            xy_native=xy,
            occluded=occluded,
            reported_visibility=reported,
            support_frames=None,
            confidence=None,
        )
        for kind, xy, occluded, reported, track_id in _sightings(row, clip.native_size)
    )


def defines_target(clip: ExternalClip, row: ExternalFrame) -> bool:
    """A frame with exactly one labelled ball; clips span the stretches of such frames."""
    return len(external_balls(clip, row)) == 1


def external_break(row: ExternalFrame) -> bool:
    return isinstance(row, TthqFrame) and bool(set(row.source_events) & TTHQ_BREAK_EVENTS)


def external_event(row: ExternalFrame) -> Event:
    return row.event if isinstance(row, TthqFrame) else "unlabeled"


def read_external_rows(clip: ExternalClip, data: bytes) -> tuple[ExternalFrameRecord, ...]:
    model = _ROWS[type(clip)]
    rows: tuple[ExternalFrameRecord, ...] = tuple(
        model.model_validate(row)
        for row in (parse_json(line) for line in data.splitlines())
    )
    return rows


def check_external_row(clip: ExternalClip, row: ExternalFrame) -> None:
    if not isinstance(row, _ROWS[type(clip)]):
        raise ValueError("Annotation rows do not match the dataset source")
    _check_values(row, clip.native_size)


def check_outside(source: ExternalSource, clips: Sequence[ExternalClip]) -> None:
    """Outside rows read as clip rows do, on frames that no clip of their video holds."""
    held: dict[str, set[int]] = defaultdict(set)
    headers: dict[str, set[tuple[object, ...]]] = defaultdict(set)
    corrections: dict[str, set[tuple[object, ...]]] = defaultdict(set)
    for clip in clips:
        held[clip.source_video].update(range(clip.source_frame_start, clip.source_frame_start + clip.frame_count))
        headers[clip.source_video].add(_video_facts(clip))
        if isinstance(clip, BallYoloClip):
            corrections[clip.recording_id].add((clip.label_shifts, clip.dropped_labels))
    for outside in source.outside_clips:
        if headers[outside.source_video] - {_video_facts(outside)}:
            raise ValueError(f"{outside.source_video}: outside rows disagree with its clips on size, offset or corrections")
        if isinstance(outside, BallYoloOutside):
            corrections[outside.recording_id].add((outside.label_shifts, outside.dropped_labels))
        for row in outside.rows:
            if row.frame_index in held[outside.source_video]:
                raise ValueError(f"{outside.source_video}: outside row on frame {row.frame_index} of a clip")
            _check_values(row, outside.native_size)
            if isinstance(outside, BallYoloOutside):
                assert isinstance(row, BallYoloFrame)
                _check_label_frame(
                    f"{outside.source_video} outside frame {row.frame_index}",
                    row,
                    outside.part_frame_offset + row.frame_index,
                    outside.label_shifts,
                    outside.dropped_labels,
                )
    differing = sorted(recording for recording, recorded in corrections.items() if len(recorded) > 1)
    if differing:
        raise ValueError(f"Ball-YOLO {differing}: clips and outside rows of one video record different corrections")


def _video_facts(record: ExternalClip | OutsideRecord) -> tuple[object, ...]:
    """What every clip and outside record of one source video must state alike."""
    if isinstance(record, BallYoloClip | BallYoloOutside):
        return (
            record.native_size,
            record.recording_id,
            record.part_frame_offset,
            record.label_shifts,
            record.dropped_labels,
        )
    return (record.native_size,)


def _check_label_frame(
    where: str,
    row: BallYoloFrame,
    frame: int,
    shifts: tuple[LabelShift, ...],
    dropped: tuple[tuple[int, int], ...],
) -> None:
    """A Ball-YOLO row shows the label that lands on its frame of the whole video."""
    if row.label_index is not None and frame != corrected_frame(row.label_index, shifts, dropped):
        raise ValueError(
            f"{where}: label {row.label_index} does not belong to this frame after the recorded corrections"
        )


def _check_values(row: ExternalFrame, native_size: Size) -> None:
    if isinstance(row, TtaFrame):
        if (row.visibility is None) != (row.raw_x is None) or (row.raw_x is None) != (
            row.raw_y is None
        ):
            raise ValueError("TTA visibility and coordinates disagree")
    elif isinstance(row, TthqFrame):
        located = row.ball_flag in (1, 2)
        if (row.raw_x is None) != (not located) or (row.raw_y is None) != (not located):
            raise ValueError("TTHQ ball flag and coordinates disagree")
        names = set(row.source_events)
        if len(names) != len(row.source_events) or not names <= TTHQ_EVENTS:
            raise ValueError(f"Unknown or repeated TTHQ events {row.source_events}")
        typed = {TTHQ_TYPED_EVENTS[name] for name in names & TTHQ_TYPED_EVENTS.keys()}
        if len(typed) > 1:
            raise ValueError("A TTHQ frame cannot be both a hit and a bounce")
        if typed != ({row.event} & {"hit", "bounce"}) or (row.event == "none" and not located):
            raise ValueError("TTHQ event disagrees with the source events")
    elif isinstance(row, BallYoloFrame):
        if (row.label_index is None) != (not row.boxes):
            raise ValueError("Ball-YOLO label file and boxes disagree")
    elif (
        isinstance(row, LatteMvFrame)
        and row.visibility == 0
        and (row.raw_x, row.raw_y) != (0, 0)
    ):
        raise ValueError("Invisible LATTE-MV rows record (0, 0)")
    width, height = native_size
    for _, xy, _, _, _ in _sightings(row, native_size):
        if xy is not None and not (0 <= xy[0] <= width - 1 and 0 <= xy[1] <= height - 1):
            raise ValueError(f"Position {xy} is off the native pixel-centre grid of {width}x{height}")


def corrected_frame(
    label: int,
    shifts: tuple[LabelShift, ...],
    dropped: tuple[tuple[int, int], ...],
) -> int | None:
    """Decoded frame of the whole Ball-YOLO video that label ``label`` shows; ``None`` if dropped."""
    if any(first <= label <= last for first, last in dropped):
        return None
    frame: int = label + sum(s.shift for s in shifts if s.first <= label <= s.last)
    return frame


def check_external_clip(clip: ExternalClip, rows: tuple[ExternalFrameRecord, ...]) -> None:
    """One target block from the first to the last single-ball frame; corrections as recorded."""
    targets = [row.frame_index for row in rows if row.is_target]
    defining = [row.frame_index for row in rows if defines_target(clip, row)]
    if (
        not defining
        or not targets
        or targets != list(range(defining[0], defining[-1] + 1))
    ):
        raise ValueError(f"{clip.clip_id}: target frames must span its single-ball frames")
    if isinstance(clip, BallYoloClip):
        for row in rows:
            assert isinstance(row, BallYoloFrame)
            _check_label_frame(
                f"{clip.clip_id} frame {row.frame_index}",
                row,
                clip.part_frame_offset + clip.source_frame_start + row.frame_index,
                clip.label_shifts,
                clip.dropped_labels,
            )

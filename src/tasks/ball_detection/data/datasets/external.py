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

Clips are cut as the generator cuts them, from one rule: a frame whose row
states exactly one ball (``single_ball``) is a target, and such frames no more
than ``merge_gap`` apart share one clip padded by ``context`` frames
(``stretches``). Release rows on frames that no clip holds stay in
``source.json`` (``outside_clips``) and are checked like clip rows
(``check_source``): each holds a release record, none states a single ball, the
values pass the clip-row checks, and for Ball-YOLO each label number matches its
frame under the video's corrections, which every clip and outside record of one
video must agree on. With all rows read, ``check_videos`` reproduces the cut of
every video, its PTS order and the facts no single row shows (TTHQ ``none``
against ``unlabeled``, a LATTE-MV row for every frame).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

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
    TthqOutside,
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


def single_ball(row: ExternalFrame, native_size: Size) -> bool:
    """A row stating exactly one ball: the generator makes every such frame a clip
    target, so no outside row states one."""
    return len(_sightings(row, native_size)) == 1


def defines_target(clip: ExternalClip, row: ExternalFrame) -> bool:
    """A frame with exactly one labelled ball; clips span the stretches of such frames."""
    return single_ball(row, clip.native_size)


def states_record(row: ExternalFrame) -> bool:
    """A row holding a release record: a TTA point, a TTHQ keypoint row or event, a
    Ball-YOLO label file, or a LATTE-MV CSV row (the CSV has one for every frame)."""
    if isinstance(row, TtaFrame):
        return row.visibility is not None
    if isinstance(row, TthqFrame):
        return row.ball_flag is not None or bool(row.source_events)
    if isinstance(row, BallYoloFrame):
        return row.label_index is not None
    if isinstance(row, LatteMvFrame):
        return True
    raise ValueError(f"Unexpected row type {type(row).__name__}")


@dataclass(frozen=True, slots=True)
class Stretch:
    """Decoded frames ``start..stop-1`` of a clip, its targets ``target_start..target_stop-1``."""

    start: int
    stop: int
    target_start: int
    target_stop: int


def stretches(frames: Sequence[int], frame_count: int, context: int, merge_gap: int) -> list[Stretch]:
    """Clip ranges around the single-ball ``frames`` of a video of ``frame_count``
    frames: frames no more than ``merge_gap`` apart share one clip, padded by
    ``context`` frames on both sides within the video; none without such a frame."""
    ordered = sorted(set(frames))
    if not ordered:
        return []
    if ordered[0] < 0 or ordered[-1] >= frame_count:
        raise ValueError(
            f"Labelled frames {ordered[0]}..{ordered[-1]} exceed the {frame_count} video frames"
        )
    runs: list[list[int]] = [[ordered[0]]]
    for frame in ordered[1:]:
        if frame - runs[-1][-1] <= merge_gap:
            runs[-1].append(frame)
        else:
            runs.append([frame])
    return [
        Stretch(
            max(0, run[0] - context),
            min(frame_count, run[-1] + 1 + context),
            run[0],
            run[-1] + 1,
        )
        for run in runs
    ]


def check_corrections(
    name: str, shifts: tuple[LabelShift, ...], dropped: tuple[tuple[int, int], ...]
) -> None:
    """Ball-YOLO correction ranges of one video run forwards and do not overlap, so a
    label has at most one correction."""
    ranges = sorted([(shift.first, shift.last) for shift in shifts] + list(dropped))
    for first, last in ranges:
        if first > last:
            raise ValueError(f"Ball-YOLO {name}: correction range {[first, last]} runs backwards")
    for (first, last), (next_first, next_last) in zip(ranges, ranges[1:], strict=False):
        if next_first <= last:
            raise ValueError(
                f"Ball-YOLO {name}: correction ranges {[first, last]} and {[next_first, next_last]} overlap"
            )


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


# Clip fields that differ between the clips of one video; the others state the video.
_PER_CLIP = frozenset({"clip_id", "frame_count", "shard", "image_index", "annotation", "source_frame_start"})


def check_source(source: ExternalSource, clips: Sequence[ExternalClip]) -> None:
    """``source.json`` against the clip headers, without reading clip rows.

    Clips of one video state the same video facts and hold disjoint frames;
    excluded items are not read; Ball-YOLO parts continue one numbering and each
    video records one set of well-formed corrections. Outside rows are on frames
    no clip holds, of a video with clips (for Ball-YOLO, of a recording with
    clips), agree with those clips, hold a release record, state no single ball
    (a clip would hold it), pass the clip-row checks and, for TTHQ, lie in the cut.
    """
    videos: dict[str, dict[str, Any]] = {}
    held: dict[str, list[tuple[int, int]]] = defaultdict(list)
    corrections: dict[str, set[tuple[object, ...]]] = defaultdict(set)
    for clip in clips:
        facts = clip.model_dump(mode="json", exclude=set(_PER_CLIP))
        if videos.setdefault(clip.source_video, facts) != facts:
            raise ValueError(f"{clip.source_video}: its clips state different video facts")
        held[clip.source_video].append((clip.source_frame_start, clip.source_frame_start + clip.frame_count))
        if isinstance(clip, BallYoloClip):
            check_corrections(clip.recording_id, clip.label_shifts, clip.dropped_labels)
            corrections[clip.recording_id].add((clip.label_shifts, clip.dropped_labels))
    for video, ranges in held.items():
        ranges.sort()
        if any(start < stop for (_, stop), (start, _) in zip(ranges, ranges[1:], strict=False)):
            raise ValueError(f"{video}: clips of one video overlap")
    read = held.keys() | {outside.source_video for outside in source.outside_clips}
    if read & source.excluded.keys():
        raise ValueError(f"Excluded release items are read: {sorted(read & source.excluded.keys())[:5]}")
    recordings = {clip.recording_id for clip in clips}
    ends = {video: max(stop for _, stop in ranges) for video, ranges in held.items()}
    for outside in source.outside_clips:
        facts = videos.get(outside.source_video)
        stated = outside.model_dump(mode="json", exclude={"dataset", "source_video", "rows"})
        if facts is None:
            # Only a Ball-YOLO part may yield no clip; its recording still has some.
            if not isinstance(outside, BallYoloOutside) or outside.recording_id not in recordings:
                raise ValueError(f"{outside.source_video}: outside rows of a video without clips")
        elif any(facts[key] != value for key, value in stated.items()):
            raise ValueError(f"{outside.source_video}: outside rows disagree with its clips on size, offset or corrections")
        if isinstance(outside, BallYoloOutside):
            check_corrections(outside.recording_id, outside.label_shifts, outside.dropped_labels)
            corrections[outside.recording_id].add((outside.label_shifts, outside.dropped_labels))
        if outside.source_video in ends:
            ends[outside.source_video] = max(ends[outside.source_video], outside.rows[-1].frame_index + 1)
        _check_outside_rows(outside, held.get(outside.source_video, []), facts)
    differing = sorted(recording for recording, recorded in corrections.items() if len(recorded) > 1)
    if differing:
        raise ValueError(f"Ball-YOLO {differing}: clips and outside rows of one video record different corrections")
    _check_parts(videos, ends)


def _check_outside_rows(
    outside: OutsideRecord, ranges: Sequence[tuple[int, int]], facts: dict[str, Any] | None
) -> None:
    # TTHQ releases annotate the authors' cut, from frame ``cut_first_frame`` on.
    first = facts["cut_first_frame"] if isinstance(outside, TthqOutside) and facts is not None else 0
    for row in outside.rows:
        where = f"{outside.source_video} outside frame {row.frame_index}"
        if any(start <= row.frame_index < stop for start, stop in ranges):
            raise ValueError(f"{outside.source_video}: outside row on frame {row.frame_index} of a clip")
        if not states_record(row):
            raise ValueError(f"{where}: states no release record")
        if single_ball(row, outside.native_size):
            raise ValueError(f"{where}: states a single ball, which a clip holds")
        if row.frame_index < first:
            raise ValueError(f"{where}: before the first frame {first} of the annotated cut")
        _check_values(row, outside.native_size)
        if isinstance(outside, BallYoloOutside):
            assert isinstance(row, BallYoloFrame)
            _check_label_frame(
                where, row, outside.part_frame_offset + row.frame_index, outside.label_shifts, outside.dropped_labels
            )


def _check_parts(videos: dict[str, dict[str, Any]], ends: dict[str, int]) -> None:
    """Ball-YOLO parts of a recording continue one numbering: a video without parts is
    the recording's only one at offset 0, part 1 starts at 0, and each part's clips and
    outside rows end before the next known part's offset."""
    parts: dict[str, dict[int | None, tuple[int, int]]] = defaultdict(dict)
    for video, facts in sorted(videos.items()):
        if facts["dataset"] != "ball_yolo":
            continue
        known = parts[facts["recording_id"]]
        if facts["part"] in known:
            raise ValueError(f"Ball-YOLO {facts['recording_id']}: two videos are part {facts['part']}")
        known[facts["part"]] = (facts["part_frame_offset"], ends[video])
    for recording, known in parts.items():
        if None in known:
            if len(known) != 1 or known[None][0] != 0:
                raise ValueError(f"Ball-YOLO {recording}: a video without parts is the only one, at offset 0")
            continue
        ordered = sorted((part, offset_end) for part, offset_end in known.items() if part is not None)
        if ordered[0][0] == 1 and ordered[0][1][0] != 0:
            raise ValueError(f"Ball-YOLO {recording}: part 1 starts at offset 0")
        for (part, (offset, end)), (later, (later_offset, _)) in zip(ordered, ordered[1:], strict=False):
            if later_offset - offset < end:
                raise ValueError(f"Ball-YOLO {recording}: part {part} holds frames past the offset of part {later}")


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
        # The release writes JSON integers, also for V0's unused coordinates.
        if row.raw_x is not None and row.raw_y is not None and not (row.raw_x.is_integer() and row.raw_y.is_integer()):
            raise ValueError(f"TTA coordinates ({row.raw_x}, {row.raw_y}) are not whole pixels")
    elif isinstance(row, TthqFrame):
        located = row.ball_flag in (1, 2)
        if (row.raw_x is None) != (not located) or (row.raw_y is None) != (not located):
            raise ValueError("TTHQ ball flag and coordinates disagree")
        names = set(row.source_events)
        if list(row.source_events) != sorted(names) or not names <= TTHQ_EVENTS:
            raise ValueError(f"TTHQ events {row.source_events} must be known names, once each, in sorted order")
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
    if isinstance(clip, TthqClip):
        early = [row.frame_index for row in rows if states_record(row)]
        if early and clip.source_frame_start + early[0] < clip.cut_first_frame:
            raise ValueError(f"{clip.clip_id}: a release row before the first frame {clip.cut_first_frame} of the cut")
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


def check_videos(
    source: ExternalSource,
    clips: Sequence[ExternalClip],
    rows_of: Callable[[ExternalClip], Sequence[ExternalFrame]],
) -> None:
    """Every video as the generator cut it, from all its clip and outside rows.

    In decoded-frame order each frame appears once and PTS increase; the clips are
    exactly the stretches of the single-ball frames (``stretches``; frames past the
    last row are unknown, so a final clip may end the video there); a TTHQ video
    with a typed event marks each other ball ``none`` and nothing else; LATTE-MV
    has a row for every frame from 0; each Ball-YOLO shift range covers a label.
    """
    outside = {record.source_video: record for record in source.outside_clips}
    by_video: dict[str, list[ExternalClip]] = defaultdict(list)
    for clip in clips:
        by_video[clip.source_video].append(clip)
    labels: dict[str, set[int]] = defaultdict(set)
    shifts: dict[str, tuple[LabelShift, ...]] = {}
    for video in sorted(by_video.keys() | outside.keys()):
        frames: list[tuple[int, ExternalFrame]] = []
        cut: list[Stretch] = []
        for clip in sorted(by_video.get(video, []), key=lambda clip: clip.source_frame_start):
            rows = rows_of(clip)
            frames += [(clip.source_frame_start + row.frame_index, row) for row in rows]
            targets = [clip.source_frame_start + row.frame_index for row in rows if row.is_target]
            cut.append(Stretch(clip.source_frame_start, clip.source_frame_start + clip.frame_count, targets[0], targets[-1] + 1))
        record = outside.get(video)
        if record is not None:
            frames += [(row.frame_index, row) for row in record.rows]
        frames.sort(key=lambda item: item[0])
        for (frame, row), (later, later_row) in zip(frames, frames[1:], strict=False):
            if later <= frame or later_row.pts <= row.pts:
                raise ValueError(f"{video}: frames {frame} and {later} repeat a frame or do not increase in PTS")
        size = by_video[video][0].native_size if video in by_video else outside[video].native_size
        single = [frame for frame, row in frames if single_ball(row, size)]
        expected = stretches(single, frames[-1][0] + 1, source.segment_context, source.segment_merge_gap)
        if cut != expected:
            raise ValueError(f"{video}: clips {cut[:3]} are not the stretches {expected[:3]} of its single-ball frames")
        if source.dataset == "tthq":
            _check_tthq_events(video, frames)
        elif source.dataset == "latte_mv" and [frame for frame, _ in frames] != list(range(len(frames))):
            raise ValueError(f"{video}: LATTE-MV states every frame from 0, rows are missing")
        elif source.dataset == "ball_yolo":
            header = by_video[video][0] if video in by_video else outside[video]
            assert isinstance(header, BallYoloClip | BallYoloOutside)
            shifts[header.recording_id] = header.label_shifts
            labels[header.recording_id] |= {
                row.label_index for _, row in frames if isinstance(row, BallYoloFrame) and row.label_index is not None
            }
    for recording, recorded in shifts.items():
        unused = [(s.first, s.last) for s in recorded if not any(s.first <= label <= s.last for label in labels[recording])]
        if unused:
            raise ValueError(f"Ball-YOLO {recording}: shift ranges {unused} cover no label")


def _check_tthq_events(video: str, frames: Sequence[tuple[int, ExternalFrame]]) -> None:
    """A video with a typed event (hit, bounce) states every other ball as ``none``;
    otherwise, and on frames without a ball, nothing is known (``unlabeled``)."""
    typed = any(isinstance(row, TthqFrame) and row.event in ("hit", "bounce") for _, row in frames)
    for frame, row in frames:
        assert isinstance(row, TthqFrame)
        if row.event in ("hit", "bounce"):
            continue
        expected = "none" if typed and row.ball_flag in (1, 2) else "unlabeled"
        if row.event != expected:
            raise ValueError(f"{video} frame {frame}: TTHQ event {row.event!r}, the video's events make it {expected!r}")

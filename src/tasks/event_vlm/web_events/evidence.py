"""Prepare isolated images for review and render time-aligned result videos."""

from __future__ import annotations

import csv
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from math import hypot
from pathlib import Path
from typing import TypeAlias

import av
import cv2
import numpy as np
from numpy.typing import NDArray

from src.tasks.annotation.prepared.contracts import sha256_file
from src.tasks.ball_detection.data.datasets.reader import BallDataset, CameraClip
from src.tasks.base.annotation.jpeg_media import decode_jpeg
from src.tasks.base.annotation.media import (
    Timeline,
    decode_range,
    encode_video,
    probe_video,
)

from .inventory import InputClip, verify_web_clip
from .labels import ClipLabels, EventLabel, ExcludedLabel

Image: TypeAlias = NDArray[np.uint8]
_FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class Evidence:
    path: Path
    width: int
    height: int


def timestamps(clip: InputClip) -> list[Fraction]:
    return [frame.clip_pts * clip.time_base for frame in clip.manifest.frames]


def _write_jpeg(path: Path, pixels: Image) -> None:
    if not cv2.imwrite(str(path), pixels, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f"could not write {path}")


def _write_review_frames(
    clip: InputClip, camera: CameraClip, directory: Path
) -> tuple[int, int]:
    if clip.media_kind == "web_jpeg":
        digest = sha256()
        for sample in camera:
            jpeg = sample.image.read_jpeg()
            digest.update(jpeg)
            (directory / f"{sample.frame_index:05d}.jpg").write_bytes(jpeg)
        if digest.hexdigest() != clip.shard_sha256:
            raise ValueError(f"Web JPEG shard hash changed: {clip.clip_id}")
        width, height = clip.web.image_size
        return width, height

    manifest = clip.manifest
    if sha256_file(clip.media_path) != manifest.sha256:
        raise ValueError(f"prepared MP4 hash changed: {clip.clip_id}")
    timeline = probe_video(clip.media_path)
    if (
        (timeline.width, timeline.height) != (manifest.width, manifest.height)
        or [pts * timeline.time_base for pts in timeline.pts] != timestamps(clip)
        or [ticks * timeline.time_base for ticks in timeline.durations]
        != [frame.duration_pts * clip.time_base for frame in manifest.frames]
    ):
        raise ValueError(f"prepared MP4 timeline differs from ledger: {clip.clip_id}")
    for frame, decoded in enumerate(
        decode_range(clip.media_path, timeline, 0, len(timeline.pts))
    ):
        _write_jpeg(directory / f"{frame:05d}.jpg", decoded.to_ndarray(format="bgr24"))
    return manifest.width, manifest.height


def _candidate_frames(ball: CameraClip, times: list[Fraction]) -> list[int]:
    # A change in an observed track brackets a contact, a cut or a tracking mistake.
    # Either side must have an observation of the same ball, so gaps are not interpolated.
    tracks = [
        {
            row.track_id: row.xy_native
            for row in frame.balls
            if row.kind == "observed"
            and row.track_id is not None
            and row.xy_native is not None
        }
        for frame in ball
    ]
    scored = []
    for i in range(1, len(times) - 1):
        before, after = float(times[i] - times[i - 1]), float(times[i + 1] - times[i])
        score = max(
            (
                hypot(
                    (tracks[i + 1][key][0] - point[0]) / after
                    - (point[0] - tracks[i - 1][key][0]) / before,
                    (tracks[i + 1][key][1] - point[1]) / after
                    - (point[1] - tracks[i - 1][key][1]) / before,
                )
                / ball.metadata.native_size[0]
                for key, point in tracks[i].items()
                if key in tracks[i - 1] and key in tracks[i + 1]
            ),
            default=0.0,
        )
        if ball[i].break_before:
            score += 10
        if score >= 0.35:
            scored.append((score, i))
    candidates: list[int] = []
    for _, frame in sorted(scored, reverse=True):
        if all(
            abs(times[frame] - times[picked]) >= Fraction(3, 20)
            for picked in candidates
        ):
            candidates.append(frame)
        if len(candidates) == 36:
            break
    return sorted(candidates)


def _sample(times: list[Fraction], offsets: Sequence[Fraction]) -> list[int]:
    return sorted(
        {min(bisect_left(times, offset), len(times) - 1) for offset in offsets}
    )


def _sheet(
    evidence: Evidence,
    path: Path,
    frames: Sequence[int],
    times: list[Fraction],
    *,
    columns: int,
    tile_width: int,
    ball: CameraClip | None = None,
) -> None:
    tile_height = round(tile_width * evidence.height / evidence.width)
    step = tile_height + 22
    sheet: Image = np.zeros(
        ((len(frames) + columns - 1) // columns * step, columns * tile_width, 3),
        dtype=np.uint8,
    )
    for i, frame in enumerate(frames):
        left = i % columns * tile_width
        top = i // columns * step
        payload = (evidence.path / "frames" / f"{frame:05d}.jpg").read_bytes()
        pixels = decode_jpeg(payload, evidence.width, evidence.height)
        tile = cv2.resize(
            pixels, (tile_width, tile_height), interpolation=cv2.INTER_AREA
        )
        if ball is not None:
            for row in ball[frame].balls:
                if row.xy_native is not None:
                    x, y = row.xy_native
                    center = (
                        round(x * tile_width / ball.metadata.native_size[0]),
                        round(y * tile_height / ball.metadata.native_size[1]),
                    )
                    color = (60, 230, 255) if row.kind == "observed" else (230, 190, 60)
                    cv2.circle(tile, center, 5, color, 1, cv2.LINE_AA)
        sheet[top : top + tile_height, left : left + tile_width] = tile
        cv2.putText(
            sheet,
            f"f{frame:05d}  {float(times[frame]):.3f}s",
            (left + 5, top + tile_height + 16),
            _FONT,
            0.45,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    _write_jpeg(path, sheet)


def prepare_evidence(
    clip: InputClip, dataset: BallDataset, directory: Path
) -> Evidence:
    # The original annotation is pinned provenance. All hints use the same
    # validated Web observations for native MP4 and scaled JPEG evidence.
    if sha256_file(clip.ball_path) != clip.ball_sha256:
        raise ValueError(f"ball annotation changed: {clip.clip_id}")
    ball = dataset.read_clip(clip.web.clip_id)
    if (
        verify_web_clip(ball, clip.manifest, clip.ball_sha256) != clip.web
        or ball.split != clip.split
        or ball.shard_sha256 != clip.shard_sha256
    ):
        raise ValueError(f"Web clip identity changed: {clip.clip_id}")
    frames = directory / "frames"
    frames.mkdir()
    width, height = _write_review_frames(clip, ball, frames)
    evidence = Evidence(directory, width, height)
    times = timestamps(clip)
    candidates = _candidate_frames(ball, times)
    overview = _sample(times, [Fraction(i, 4) for i in range(int(times[-1] * 4) + 1)])
    if overview[-1] != len(times) - 1:
        overview.append(len(times) - 1)
    for start in range(0, len(overview), 12):
        page = overview[start : start + 12]
        _sheet(
            evidence,
            directory / f"overview-{start // 12 + 1:02d}.jpg",
            page,
            times,
            columns=3,
            tile_width=400,
        )

    detail = directory / "details"
    detail.mkdir()
    for frame in candidates:
        nearby = _sample(
            times,
            [times[frame] + Fraction(i, 1000) for i in (-120, -60, -25, 0, 25, 70)],
        )
        _sheet(
            evidence,
            detail / f"{frame:05d}.jpg",
            nearby,
            times,
            columns=3,
            tile_width=420,
            ball=ball,
        )

    with (directory / "ball-hints.tsv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            (
                "frame",
                "seconds",
                "candidate",
                "break",
                "reviewed",
                "balls (track:status:x,y)",
                "notes",
            )
        )
        for hint, seconds in zip(ball, times, strict=True):
            observations = " ".join(
                f"{item.track_id}:{item.reported_visibility}:"
                + (
                    ",".join(f"{coord:g}" for coord in item.xy_native)
                    if item.xy_native is not None
                    else "-"
                )
                for item in hint.balls
            )
            writer.writerow(
                (
                    hint.frame_index,
                    f"{float(seconds):.6f}",
                    hint.frame_index in candidates,
                    hint.break_before,
                    hint.reviewed,
                    observations,
                    hint.notes,
                )
            )
    return evidence


def _review_frames(
    evidence: Evidence, timeline: Timeline, labels: ClipLabels
) -> Iterator[tuple[av.VideoFrame, int, int]]:
    contacts: list[EventLabel | ExcludedLabel] = [
        *labels.events,
        *labels.excluded_events,
    ]
    contacts.sort(key=lambda row: row.frame)
    for index, (pts, duration) in enumerate(
        zip(timeline.pts, timeline.durations, strict=True)
    ):
        pixels = decode_jpeg(
            (evidence.path / "frames" / f"{index:05d}.jpg").read_bytes(),
            evidence.width,
            evidence.height,
        )
        seconds = pts * timeline.time_base
        line_height = max(16, evidence.height // 26)
        lines = [(f"f{index:05d}  {float(seconds):.3f}s", (240, 240, 240))]
        for row in contacts:
            if (
                abs(seconds - row.clip_pts * timeline.time_base) <= Fraction(1, 5)
                or row.frame == index
            ):
                exact = " *" if row.frame == index else ""
                if isinstance(row, EventLabel):
                    event, color = f"{row.subtype} {row.status}", (80, 245, 140)
                else:
                    event, color = "EXCLUDED", (90, 185, 255)
                lines.append((f"{row.id}  f{row.frame}  {event}{exact}", color))
        if any(row.start <= index <= row.end for row in labels.unlabelable):
            lines.append(("UNLABELABLE", (80, 150, 255)))
        for line, (message, color) in enumerate(lines):
            y = (line + 1) * line_height - 4
            scale = line_height / 32
            cv2.putText(
                pixels, message, (9, y), _FONT, scale, (0, 0, 0), 4, cv2.LINE_AA
            )
            cv2.putText(pixels, message, (9, y), _FONT, scale, color, 1, cv2.LINE_AA)
        yield av.VideoFrame.from_ndarray(pixels, format="bgr24"), pts, duration


def render_overlay(
    clip: InputClip, evidence: Evidence, labels: ClipLabels, path: Path
) -> None:
    frames = clip.manifest.frames
    timeline = Timeline(
        evidence.width,
        evidence.height,
        clip.time_base,
        Fraction(clip.manifest.nominal_fps).limit_denominator(1001),
        tuple(frame.clip_pts for frame in frames),
        tuple(frame.duration_pts for frame in frames),
    )
    encode_video(
        path,
        width=timeline.width,
        height=timeline.height,
        time_base=timeline.time_base,
        rate=timeline.rate,
        frames=_review_frames(evidence, timeline, labels),
        crf=20,
        preset="fast",
    )

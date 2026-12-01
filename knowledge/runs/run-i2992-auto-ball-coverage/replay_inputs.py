"""Read only the pinned sources used by the #2992 diagnostic."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from src.tennis_scene.evaluation.ball3d.coverage import BallSamples, TimedBall

from src.tennis_scene.analytics.ingest.v4_reader import (
    SERVE_SUBTYPES,
    V4Event,
    _BenchmarkFiles,
    _read_clip,
    _splits,
)
from src.tennis_scene.analytics.outcome_gt.serve_evidence import (
    ServeEvidence,
    classify_serve_attempts,
    read_serve_observations,
)
from src.tennis_scene.analytics.outcome_gt.vocabulary import (
    MEIJI_SERVE_OBSERVATIONS_SHA256,
    TERMINAL_GT_SHA256,
)
from src.tennis_scene.analytics.point_outcome.ground_truth import (
    ClipTimeline,
    GroundTruthPoint,
    parse_ground_truth,
)
from src.tennis_scene.analytics.point_outcome.inputs import (
    ObservationClip,
    _decode_observations,
    _read_assembly,
    read_unlabeled_observations,
)
from src.utils.checksum import dual_sha256
from src.utils.io import load_json

DATASET_ID = "meiji_4cam"
VIDEO_ID = "video_000"
V5_PIN = "50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7"
V5_SUMS_PIN = "d9a1d0ce37955b811ee4550d9f4839bd0007ae891faba60a6653df98a8fa6e0b"
TIMELINE_PIN = "72edbb7d12e4dd248447f16d2970a5c97ca0c3acc0e5f8f4cc10af2d21cfec06"
C3_S3_PIN = "9442ffc9646aff282b5e7d4d464472226c616f4f608af2a3ef5bed9ce1768918"
SETTINGS_PIN = "9e0ffdabf7bd9e112ee0f3c6526a46a5c1309e96e4c2394696ab6e9c9e369607"
C6_PIN = "22926c2deb6693f58336bb8822136ff74f43f675276d2e26a343c70d7a5ded9a"
REFERENCE_PINS = {
    "v5_manifest": V5_PIN,
    "v5_sha256sums": V5_SUMS_PIN,
    "reference_timeline": TIMELINE_PIN,
    "c3_oracle_export": C3_S3_PIN,
    "match_settings": SETTINGS_PIN,
    "terminal_gt": TERMINAL_GT_SHA256,
    "serve_observations": MEIJI_SERVE_OBSERVATIONS_SHA256,
}


@dataclass(frozen=True, slots=True)
class ServeSpan:
    start: int
    landing: int | None
    reply: int | None


@dataclass(frozen=True, slots=True)
class ReferenceClip:
    split: str
    observations: ObservationClip
    start: float
    end: float
    pairs: tuple[Mapping[str, Any], ...]
    truth: GroundTruthPoint
    opening: int | None
    serve_frames: tuple[int | None, ...]
    serve_evidence: tuple[ServeEvidence, ...]
    serve_spans: tuple[ServeSpan, ...]

    @property
    def times(self) -> NDArray[np.float64]:
        return self.start + np.arange(self.observations.frames) / self.observations.fps

    @property
    def point_bounds(self) -> tuple[float, float]:
        fps = self.observations.fps
        left = self.start if self.opening is None else self.start + self.opening / fps
        terminal = self.truth.terminal_frame
        right = self.end if terminal is None else self.start + terminal / fps
        if right <= left:
            raise ValueError(
                f"{self.observations.clip_id}: reference point has empty bounds"
            )
        return left, right


def require_pin(path: Path, digest: str) -> None:
    if dual_sha256(path) != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")


def checked_json(path: Path, digest: str) -> dict[str, Any]:
    require_pin(path, digest)
    result: dict[str, Any] = load_json(path)
    return result


def ball_samples(observed: ObservationClip) -> BallSamples:
    valid = observed.arrays["ball_3d_valid"]
    return BallSamples(observed.arrays["ball_3d"], valid, valid)


def select_clips(
    assignments: Mapping[str, str],
    timeline: Sequence[dict[str, Any]],
    *,
    pilot: bool,
) -> list[dict[str, Any]]:
    rows = {row["clip_id"]: row for row in timeline}
    if (
        len(rows) != len(timeline)
        or rows.keys() != assignments.keys()
        or any(rows[key]["split"] != split for key, split in assignments.items())
    ):
        raise ValueError("Frozen timeline and release splits disagree")
    selected = [
        rows[key]
        for key, split in assignments.items()
        if split in ("train", "val")
        and (
            not pilot
            or 150 <= rows[key]["global_start_sec"] < rows[key]["global_end_sec"] <= 450
        )
    ]
    expected = {"train": 10, "val": 1} if pilot else {"train": 47, "val": 11}
    if any(
        sum(row["split"] == split for row in selected) != count
        for split, count in expected.items()
    ):
        raise ValueError("Unexpected scope for the frozen train/val split")
    return sorted(selected, key=lambda row: row["global_start_sec"])


def serve_spans(
    events: Sequence[V4Event],
    serve_ids: Sequence[str | None],
    terminal: int | None,
) -> tuple[ServeSpan, ...]:
    adopted = [e for e in events if e.adopted_in_v4 and e.in_point]
    by_id = {e.source_event_id: e for e in adopted}
    spans = []
    for key in serve_ids:
        if key is None:
            continue
        serve = by_id[key]
        following = [
            event
            for event in adopted
            if serve.frame < event.frame
            and (terminal is None or event.frame <= terminal)
        ]
        # The next shot, including a new serve, ends the previous ball flight.
        next_shot = next((event for event in following if event.kind == "shot"), None)
        landing = next(
            (
                event.frame
                for event in following
                if event.kind == "bounce"
                and (next_shot is None or event.frame < next_shot.frame)
            ),
            None,
        )
        reply = (
            next_shot.frame
            if next_shot is not None
            and next_shot.subtype not in SERVE_SUBTYPES
            and serve.court_side in (-1, 1)
            and next_shot.court_side == -serve.court_side
            else None
        )
        spans.append(ServeSpan(serve.frame, landing, reply))
    return tuple(spans)


def _pair_rows(path: Path, keys: set[str]) -> dict[str, list[Mapping[str, Any]]]:
    export = checked_json(path, C3_S3_PIN)
    runs = export["ingest_runs"]
    if (
        len(runs) != 1
        or runs[0]["v4_manifest_sha256"] != V5_PIN
        or runs[0]["summary_json"]["match_settings_sha256"] != SETTINGS_PIN
    ):
        raise ValueError("S3 must come from the frozen v5 C3 export")
    clips = {
        row["id"]: row["clip_id"] for row in export["clips"] if row["clip_id"] in keys
    }
    if len(clips) != len(keys) or set(clips.values()) != keys:
        raise ValueError("C3 S3 export does not cover the selected clips")
    pairs: dict[str, list[Mapping[str, Any]]] = {key: [] for key in keys}
    for row in export["team_pair_assignments"]:
        key = clips.get(row["clip_id"])
        if key is not None:
            pairs[key].append(row)
    return pairs


def load_reference_clips(
    v5: Path,
    timeline_path: Path,
    s3_path: Path,
    terminal_gt: Path,
    serves_path: Path,
    *,
    pilot: bool,
) -> list[ReferenceClip]:
    manifest = checked_json(v5 / "manifest.json", V5_PIN)
    sums = v5 / "SHA256SUMS"
    require_pin(sums, V5_SUMS_PIN)
    files = _BenchmarkFiles(v5, sums.read_bytes())
    rows = {row["clip_id"]: row for row in manifest["clips"]}
    assignments = _splits(manifest, set(rows))
    timeline = checked_json(timeline_path, TIMELINE_PIN)
    if (
        timeline["release_manifest_sha256"] != V5_PIN
        or timeline["terminal_gt_sha256"] != TERMINAL_GT_SHA256
    ):
        raise ValueError("The reference timeline pins a different release or GT")
    selected = select_clips(assignments, timeline["clips"], pilot=pilot)
    keys = {row["clip_id"] for row in selected}
    pairs = _pair_rows(s3_path, keys)
    gt = checked_json(terminal_gt, TERMINAL_GT_SHA256)
    # Parse GT only for the selected clip timelines. The source GT digest is
    # checked above, before extracting the selection from its inventory.
    selected_gt = [row for row in gt["points"] if row["clip_id"] in keys]
    gt_by_key = {row["clip_id"]: row for row in selected_gt}
    if gt_by_key.keys() != keys or len(selected_gt) != len(keys):
        raise ValueError(
            "The terminal GT inventory is missing a selected clip or repeats it"
        )

    annotations = {
        key: _read_clip(
            files,
            rows[key],
            assignments[key],
            DATASET_ID,
            verify_scene_exports=False,
            scene_schema_version=5,
        )
        for key in keys
    }
    clip_timelines = {
        key: ClipTimeline(
            key,
            clip.clip.num_frames,
            clip.clip.fps,
            frozenset(clip.clip.camera_ids),
            gt_by_key[key]["match_point_key"],
            gt_by_key[key]["winner_team"],
            tuple(event for event in clip.events if event.adopted_in_v4),
        )
        for key, clip in annotations.items()
    }
    truth = parse_ground_truth(
        json.dumps({**gt, "points": selected_gt}).encode(),
        "selected rows of the pinned C1 GT",
        clip_timelines.values(),
    ).reference
    serves, _ = read_serve_observations(
        serves_path,
        MEIJI_SERVE_OBSERVATIONS_SHA256,
        gt_sha256=TERMINAL_GT_SHA256,
        video_id=VIDEO_ID,
    )
    assert serves is not None
    result = []
    for row in selected:
        key = row["clip_id"]
        clip = annotations[key]
        observed = read_unlabeled_observations(v5, rows[key])
        if (
            clip.global_start_sec,
            clip.global_end_sec,
            observed.frames,
            observed.fps,
        ) != (
            row["global_start_sec"],
            row["global_end_sec"],
            row["num_frames"],
            row["fps"],
        ):
            raise ValueError(f"{key}: v5 observations and the frozen clock differ")
        point = truth.points[key]
        events = {event.source_event_id: event for event in clip.events}
        serve_ids = tuple(attempt.source_event_id for attempt in point.serve_attempts)
        frames = tuple(
            None if event is None else events[event].frame for event in serve_ids
        )
        opening = frames[0] if frames else None
        if (opening, point.terminal_frame) != (
            row["reference_opening_frame"],
            row["reference_terminal_frame"],
        ):
            raise ValueError(
                f"{key}: the reference anchors do not match the C1 timeline"
            )
        result.append(
            ReferenceClip(
                clip.split,
                observed,
                clip.global_start_sec,
                clip.global_end_sec,
                tuple(pairs[key]),
                point,
                opening,
                frames,
                classify_serve_attempts(
                    point, clip_timelines[key], serves.get(key, {})
                ),
                serve_spans(clip.events, serve_ids, point.terminal_frame),
            )
        )
    return result


def load_pilot(root: Path, clips: Sequence[ReferenceClip]) -> list[TimedBall]:
    manifest = checked_json(root / "manifest.json", C6_PIN)
    tracks = []
    for row in manifest["clips"]:
        ref = row["clip_json"]
        meta = checked_json(root / ref["path"], ref["sha256"])
        start, end = meta["global_start_sec"], meta["global_end_sec"]
        if not any(start < clip.end and clip.start < end for clip in clips):
            continue
        directory, index, base = _read_assembly(root, row)
        ball = _decode_observations(
            directory, index, base, row, ("ball_3d", "ball_3d_valid")
        )
        if (meta["clip_id"], meta["fps"], meta["num_frames"]) != (
            ball.clip_id,
            ball.fps,
            ball.frames,
        ):
            raise ValueError(f"C6 window has a different clock: {ball.clip_id}")
        tracks.append(TimedBall(start, end, ball.fps, ball_samples(ball)))
    return tracks


def load_track(path: Path, digest: str) -> list[TimedBall]:
    """Read C6's chunk track arrays plus explicit directly observed support."""
    require_pin(path, digest)
    with np.load(path, allow_pickle=False) as archive:
        times = archive["times"]
        fps = float(archive["fps"].item())
        chunks = archive["chunk_starts"]
        if "observed" not in archive:
            raise ValueError("A candidate track must declare its observed mask")
        samples = BallSamples(
            archive["positions"], archive["observed"], archive["valid"]
        )
    n = len(samples.available)
    if (
        n == 0
        or times.shape != (n,)
        or times.dtype != np.float64
        or not isfinite(fps)
        or fps <= 0
        or not np.isfinite(times).all()
        or not np.allclose(times, times[0] + np.arange(n) / fps, atol=1e-8, rtol=0)
        or chunks.ndim != 1
        or chunks.dtype.kind not in "iu"
        or len(chunks) == 0
        or chunks[0] != 0
        or np.any(chunks[1:] <= chunks[:-1])
        or chunks[-1] >= n
    ):
        raise ValueError(
            "Full-length tracks require the common integer frame clock and ordered chunk starts"
        )
    end_sec = times[0] + n / fps
    return [
        TimedBall(
            float(times[start]),
            float(times[end] if end < n else end_sec),
            fps,
            BallSamples(
                samples.positions[start:end],
                samples.observed[start:end],
                samples.available[start:end],
            ),
        )
        for start, end in zip(chunks, [*chunks[1:], n], strict=True)
    ]

"""Render synced image panels and court-space trajectories from the fixed val run."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from fixed_inputs import (
    FixedInputs,
    Trace,
    input_arguments,
    load_preparation,
    source_diagonal_scale,
    verify_file,
)
from numpy.typing import NDArray
from predict import TRACE_SCHEMA

from src.tennis_scene.evaluation.ball3d.loco import LocoRun, load_loco_run
from src.tennis_scene.evaluation.ball3d.storage import load_typed, read_json
from src.tennis_scene.pipeline.components.ball.selection.contracts import (
    BallCandidateSet,
    SelectionReason,
)
from src.tennis_scene.pipeline.observation_types import inside_image
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic

METHODS = ("R", "C", "W8", "G8")
COLORS = {
    "R": (215, 196, 96),
    "C": (100, 210, 255),
    "W8": (248, 127, 212),
    "G8": (125, 150, 255),
}
REF_COLOR = (96, 235, 125)
WIDTH, HEIGHT = 1720, 990


@dataclass(frozen=True)
class Example:
    category: str
    clip: str
    camera: str
    frame: int
    method: str
    evidence: dict[str, Any]


def find_examples(
    fixed: FixedInputs,
    prepared: Path,
    manifest: dict[str, Any],
    paths: dict[str, Path],
    receipts: dict[str, Any],
) -> dict[str, Example]:
    choices: dict[str, tuple[float, Example]] = {}

    def offer(priority: float, example: Example) -> None:
        if example.category not in choices or priority > choices[example.category][0]:
            choices[example.category] = (priority, example)

    for clip in fixed.members("val"):
        geometry = fixed.geometry(clip)
        identity = geometry.identity
        _, views, _ = fixed.load_prepared(
            clip, prepared / clip, manifest["clips"][clip]
        )
        refs, events = fixed.references(identity)
        reference = refs["external"]
        width = 10 * source_diagonal_scale(identity.source_size_wh)
        windows = events.windows()
        for index, camera in enumerate(identity.camera_ids):
            selected = load_traces(clip, camera, paths, receipts)
            known = reference.present["observed"][index]
            errors = {
                name: np.linalg.norm(
                    trace.selected.uv_px - reference.uv_px[index], axis=1
                )
                for name, trace in selected.items()
            }
            matches = {
                name: trace.selected.observed
                & inside_image(trace.selected.uv_px, identity.source_size_wh)
                & (errors[name] < width)
                & known
                for name, trace in selected.items()
            }
            for name in ("W8", "G8"):
                trace = selected[name]
                reselected = trace.rank > 1
                improved = (matches[name] & ~matches["C"]) & ~matches["R"]
                for frame in np.flatnonzero(improved):
                    offer(
                        100 * int(reselected[frame]) - float(errors[name][frame]),
                        Example(
                            "recovery",
                            clip,
                            camera,
                            int(frame),
                            name,
                            {
                                "rank": int(trace.rank[frame]),
                                "error_px": float(errors[name][frame]),
                                "raw_matches_10px": False,
                                "current_matches_10px": False,
                            },
                        ),
                    )
                wrong = (
                    known
                    & trace.selected.observed
                    & inside_image(trace.selected.uv_px, identity.source_size_wh)
                    & (errors[name] >= 2 * width)
                    & reselected
                )
                for frame in np.flatnonzero(wrong):
                    offer(
                        float(errors[name][frame]) + 1000 * int(matches["C"][frame]),
                        Example(
                            "wrong-recovery",
                            clip,
                            camera,
                            int(frame),
                            name,
                            {
                                "rank": int(trace.rank[frame]),
                                "error_px": float(errors[name][frame]),
                                "current_matches_10px": bool(matches["C"][frame]),
                            },
                        ),
                    )
                for kind in ("shot", "bounce", "net"):
                    harm = windows[kind] & matches["C"] & ~matches[name]
                    for frame in np.flatnonzero(harm):
                        contact = int(
                            events.frames[kind][
                                np.argmin(np.abs(events.frames[kind] - frame))
                            ]
                        )
                        offer(
                            20
                            - abs(contact - frame)
                            + int(trace.selected.observed[frame]),
                            Example(
                                "contact-loss",
                                clip,
                                camera,
                                int(frame),
                                name,
                                {
                                    "contact": kind,
                                    "contact_frame": contact,
                                    "current_matches_10px": True,
                                    "new_output_emitted": bool(
                                        trace.selected.observed[frame]
                                    ),
                                },
                            ),
                        )
            observed = selected["G8"].selected.observed
            times = views[index].model.timestamps_seconds
            if times is None:
                raise ValueError(
                    "Long-gap examples require verified presentation times"
                )
            missing = ~observed
            transitions = np.flatnonzero(np.diff(np.r_[False, missing, False])).reshape(
                -1, 2
            )
            for first, stop in transitions:
                # Prefer sustained missing output with a visible ball and usable current output.
                duration = float(times[stop - 1] - times[first])
                candidates = np.flatnonzero(matches["C"][first:stop]) + first
                if duration < 0.20 or not len(candidates):
                    continue
                frame = int(
                    candidates[np.argmin(abs(candidates - (first + stop - 1) / 2))]
                )
                offer(
                    duration * int(known[first:stop].sum()) / (stop - first),
                    Example(
                        "long-gap",
                        clip,
                        camera,
                        frame,
                        "G8",
                        {
                            "gap_start_frame": int(first),
                            "gap_end_frame_inclusive": int(stop - 1),
                            "gap_duration_seconds": duration,
                            "observed_reference_frames": int(known[first:stop].sum()),
                        },
                    ),
                )
    expected = {"recovery", "wrong-recovery", "contact-loss", "long-gap"}
    if choices.keys() != expected:
        raise ValueError(
            f"No qualifying video case for {sorted(expected - choices.keys())}"
        )
    return {key: record for key, (_, record) in choices.items()}


def load_traces(
    clip: str, camera: str, paths: dict[str, Path], receipts: dict[str, Any]
) -> dict[str, Trace]:
    return {
        name: load_typed(
            path / clip / "trace" / camera,
            Trace,
            schema=TRACE_SCHEMA,
            expected_sha256=receipts[name]["results"][clip]["trace_sha256"][camera],
        )
        for name, path in paths.items()
    }


def label(
    image: NDArray[np.uint8],
    value: str,
    xy: tuple[int, int],
    scale: float = 0.52,
    color: tuple[int, int, int] = (234, 239, 242),
) -> None:
    cv2.putText(
        image, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA
    )


def panel(
    canvas: NDArray[np.uint8],
    frame: NDArray[np.uint8],
    xy: tuple[int, int],
    crop: tuple[int, int, int, int],
    source_frame: int,
    name: str,
    trace: Trace,
    table: BallCandidateSet,
    reference: NDArray[np.float64] | None,
) -> None:
    x, y = xy
    left, top, right, bottom = crop
    width, height = 500, 281
    image = cv2.resize(frame[top:bottom, left:right], (width, height))

    def mark(
        point: NDArray, color: tuple[int, int, int], radius: int, caption: str
    ) -> None:
        u, v = (point - [left, top]) * [width / (right - left), height / (bottom - top)]
        if 0 <= u < width and 0 <= v < height:
            p = int(u), int(v)
            cv2.circle(image, p, radius, color, 1, cv2.LINE_AA)
            if caption:
                label(image, caption, (p[0] + radius + 3, p[1] - 3), 0.38, color)

    overview = cv2.resize(frame, (136, 76))
    scale = np.array([136 / frame.shape[1], 76 / frame.shape[0]])
    cv2.rectangle(
        overview,
        tuple((np.array([left, top]) * scale).astype(int)),
        tuple((np.array([right, bottom]) * scale).astype(int)),
        (205, 205, 205),
        1,
    )
    for index in np.flatnonzero(table.eligible[source_frame]):
        mark(table.uv_px[source_frame, index], (205, 205, 205), 3, str(index + 1))
    if reference is not None:
        mark(reference, REF_COLOR, 8, "ref")
        cv2.circle(overview, tuple((reference * scale).astype(int)), 3, REF_COLOR, 1)
    observed = bool(trace.selected.observed[source_frame])
    rank = int(trace.rank[source_frame])
    reason = SelectionReason(trace.reason[source_frame]).name
    if name == "R" and observed:
        reason = "ARGMAX"
    before = trace.selected.before_loess_uv_px
    if observed and before is not None:
        mark(before[source_frame], (220, 215, 95), 5, "pre")
    if observed:
        mark(trace.selected.uv_px[source_frame], COLORS[name], 11, name)
        cv2.circle(
            overview,
            tuple((trace.selected.uv_px[source_frame] * scale).astype(int)),
            4,
            COLORS[name],
            1,
        )
    image[8:84, 8:144] = overview
    canvas[y + 36 : y + 36 + height, x : x + width] = image
    label(
        canvas,
        f"{name}   {reason}   rank {'-' if rank == 0 else rank}",
        (x, y + 24),
        0.62,
        COLORS[name],
    )
    position = trace.selected.uv_px[source_frame]
    bottom_text = (
        f"Selected ({position[0]:.1f}, {position[1]:.1f}) px  score {trace.selected.confidence[source_frame]:.3f}"
        if observed
        else "No selected observation"
    )
    label(canvas, bottom_text, (x, y + height + 61), 0.5)


def trajectory_panel(
    canvas: NDArray[np.uint8],
    run: dict[str, LocoRun],
    frame: int,
    dimension: int,
    panel_top: int,
    label_text: str,
) -> None:
    # Both projections place the court length left to right.
    x, y, width, height = 1122, panel_top, 552, 333
    label(canvas, label_text, (x, y - 16), 0.64)
    vx = (-14.5, 14.5)
    vy = (-6.5, 6.5) if dimension == 0 else (-0.25, 4.5)

    def coord(y_court: float, other: float) -> tuple[int, int]:
        return (
            round(x + width * (y_court - vx[0]) / (vx[1] - vx[0])),
            round(y + height * (vy[1] - other) / (vy[1] - vy[0])),
        )

    cv2.rectangle(canvas, (x, y), (x + width, y + height), (75, 82, 91), 1)
    if dimension == 0:
        cv2.rectangle(
            canvas, coord(-11.885, 5.485), coord(11.885, -5.485), (95, 107, 113), 1
        )
        cv2.rectangle(
            canvas, coord(-11.885, 4.115), coord(11.885, -4.115), (82, 95, 104), 1
        )
        cv2.line(canvas, coord(0, -5.485), coord(0, 5.485), (95, 107, 113), 1)
    else:
        cv2.line(canvas, coord(-11.885, 0), coord(11.885, 0), (95, 107, 113), 1)
        cv2.line(canvas, coord(0, 0), coord(0, 0.914), (95, 107, 113), 1)
    for name, prediction in run.items():
        ball = prediction.folds[0].result
        start = max(0, frame - 18)
        for n in range(start, frame + 1):
            if not ball.valid[n]:
                continue
            px = coord(ball.positions[n, 1], ball.positions[n, dimension])
            if not (x <= px[0] <= x + width and y <= px[1] <= y + height):
                continue
            cv2.circle(
                canvas, px, 5 if n == frame else 2, COLORS[name], -1, cv2.LINE_AA
            )


def trajectories(
    canvas: NDArray[np.uint8], run: dict[str, LocoRun], frame: int
) -> None:
    trajectory_panel(canvas, run, frame, 0, 134, "Court x-y (m)")
    trajectory_panel(canvas, run, frame, 2, 542, "Court y-height (m)")


def matching_frames(
    media: Path, start: int, stop: int, times: NDArray[np.float64]
) -> Iterator[tuple[int, NDArray[np.uint8]]]:
    with av.open(str(media)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        origin = None
        for index, frame in enumerate(islice(container.decode(stream), stop)):
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"Source PTS disappeared at frame {index}")
            timestamp = frame.pts * frame.time_base
            if origin is None:
                origin = timestamp
            if abs(float(timestamp - origin) - times[index]) > 1e-9:
                raise ValueError(f"Source PTS changed at frame {index}")
            if index >= start:
                pixels: NDArray[np.uint8] = frame.to_ndarray(format="bgr24")
                yield index, pixels


def encode_case(
    fixed: FixedInputs,
    prepared: Path,
    manifest: dict[str, Any],
    output: Path,
    paths: dict[str, Path],
    receipts: dict[str, Any],
    case: Example,
) -> dict[str, Any]:
    clip, camera = case.clip, case.camera
    identity = fixed.geometry(clip).identity
    _, views, _ = fixed.load_prepared(clip, prepared / clip, manifest["clips"][clip])
    index = identity.camera_ids.index(camera)
    table = views[index].candidates
    refs, events = fixed.references(identity)
    ref, audit = refs["external"], refs["audit"]
    event_windows = events.windows()
    traces = load_traces(clip, camera, paths, receipts)
    runs = {
        name: load_loco_run(
            path / clip / "loco",
            expected_sha256=receipts[name]["results"][clip]["run_sha256"],
        )
        for name, path in paths.items()
    }
    media = fixed.media(identity, camera)
    verify_file(media, identity.video_sha256[camera])
    start, stop = max(0, case.frame - 36), min(identity.num_frames, case.frame + 37)
    target = output / f"{case.category}.mp4"
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        f"{identity.fps / 3:.9f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "fast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    times = views[index].model.timestamps_seconds
    if times is None:
        raise ValueError("Expected the verified source presentation times")
    wrote = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None
        try:
            for t, frame in matching_frames(media, start, stop, times):
                xy = ref.uv_px[index, t] if ref.present["observed"][index, t] else None
                focus = xy if xy is not None else ref.uv_px[index, case.frame]
                source_w, source_h = identity.source_size_wh
                crop_w, crop_h = min(760, source_w), min(428, source_h)
                left = int(np.clip(focus[0] - crop_w / 2, 0, source_w - crop_w))
                top = int(np.clip(focus[1] - crop_h / 2, 0, source_h - crop_h))
                crop = left, top, left + crop_w, top + crop_h
                canvas: NDArray[np.uint8] = np.full(
                    (HEIGHT, WIDTH, 3), (26, 28, 34), np.uint8
                )
                label(
                    canvas,
                    f"{case.category.upper()}   {clip}   {camera}   source frame {t} (focus {case.frame})",
                    (30, 48),
                    0.9,
                )
                event_label = ", ".join(
                    kind
                    for kind, mask in event_windows.items()
                    if kind != "away" and mask[t]
                )
                audit_label = (
                    "visible audit" if audit.present["observed"][index, t] else ""
                )
                label(
                    canvas, f"{event_label}  {audit_label}", (30, 77), 0.57, REF_COLOR
                )
                for i, name in enumerate(METHODS):
                    panel(
                        canvas,
                        frame,
                        (30 + 530 * (i % 2), 105 + 385 * (i // 2)),
                        crop,
                        t,
                        name,
                        traces[name],
                        table,
                        xy,
                    )
                trajectories(canvas, runs, t)
                label(
                    canvas,
                    "Green: observed 2D reference | Grey: eligible candidate ranks | Cyan: before LOESS",
                    (30, 900),
                    0.58,
                )
                label(
                    canvas,
                    "All 4 views, court axes, past 18 source frames. Missing 3D points leave holes.",
                    (30, 930),
                    0.54,
                )
                label(
                    canvas,
                    "Shared crop across methods. Off-crop selections retain their coordinates in the labels.",
                    (30, 960),
                    0.54,
                )
                encoder.stdin.write(canvas.tobytes())
                wrote += 1
        finally:
            encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {case.category}")
    metadata = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,nb_frames",
                "-of",
                "json",
                str(target),
            ],
            text=True,
        )
    )["streams"][0]
    if (
        wrote != stop - start
        or int(metadata["nb_frames"]) != wrote
        or (
            metadata["width"],
            metadata["height"],
        )
        != (WIDTH, HEIGHT)
    ):
        raise ValueError("Encoded comparison video has unexpected video metadata")
    return {
        **asdict(case),
        "filename": target.name,
        "sha256": dual_sha256(target),
        "size_bytes": target.stat().st_size,
        "source_start_frame": start,
        "source_end_frame_inclusive": stop - 1,
        "video": metadata,
        "run_sha256": {
            name: receipts[name]["results"][clip]["run_sha256"] for name in METHODS
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_arguments(parser)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    fixed = FixedInputs(args.evidence_root, args.geometry_root, args.archived_clips)
    stage, prepared = args.output / "val", args.output / "prepared/val"
    manifest = load_preparation(fixed, prepared, "val")
    selected = read_json(stage / "selection-candidate.json")
    verify_file(stage / "metrics.json", selected["val_metrics_sha256"])
    paths = {
        name: stage / "predictions" / selected["prediction_tags"][name]
        for name in METHODS
    }
    receipts = {
        name: read_json(path / "predictions.json") for name, path in paths.items()
    }
    cases = find_examples(fixed, prepared, manifest, paths, receipts)
    output = args.output / "review"
    output.mkdir(parents=True, exist_ok=False)
    result = {}
    for name, case in cases.items():
        result[name] = encode_case(
            fixed, prepared, manifest, output, paths, receipts, case
        )
        print(f"Rendered {name}: {case.clip}/{case.camera}/{case.frame}", flush=True)
    write_json_atomic(
        output / "review-manifest.json", {"split": "val", "examples": result}
    )


if __name__ == "__main__":
    main()

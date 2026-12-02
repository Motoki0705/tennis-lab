"""Render synchronized source-frame panels for the fixed evaluation cohort."""

from __future__ import annotations

import argparse
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zlib import crc32

import cv2
import numpy as np
from baseline_inputs import open_baseline
from media_plan import MediaSeries, decode_frames, open_series
from numpy.typing import NDArray
from protocol import (
    CAMERAS,
    CLIP_FRAMES,
    COMMON_SCORE,
    EVALUATION_SHA256,
    FPS_DENOMINATOR,
    FPS_NUMERATOR,
    SOURCE_ID,
    SOURCE_SHA256,
)
from sequence_contract import StepOutput, TrackRows
from sequence_outputs import read_receipt, read_sidecar

from src.tennis_scene.evaluation.player_pose.bundle import (
    load_manifest,
    load_reference_frames,
    pinned_file,
)
from src.tennis_scene.evaluation.player_pose.reference import BoxQuality
from src.tennis_scene.evaluation.player_pose.scoring import Predictions
from src.utils.checksum import dual_sha256
from src.utils.io import write_json_atomic

FOCUS = {"004": ("cam3", 282), "028": ("cam3", 641)}
PLAYBACK_DIVISOR = 4
ORIGINS = {0: "decoder", 1: "held/predicted", 2: "unknown"}
Color = tuple[int, int, int]


@dataclass(frozen=True)
class BoxMark:
    xyxy: tuple[int, int, int, int]
    label: str
    color: Color
    dashed: bool = False


def _mark(
    box: Sequence[float], label: str, color: Color, dashed: bool = False
) -> BoxMark:
    x0, y0, x1, y1 = [round(float(value)) for value in box]
    return BoxMark((x0, y0, x1, y1), label, color, dashed)


def track_marks(
    rows: TrackRows, series: tuple[str, str], score: float
) -> list[BoxMark]:
    marks = []
    for box, confidence, ident, origin in zip(
        rows.boxes_xyxy,
        rows.scores,
        rows.track_ids,
        rows.origin,
        strict=True,
    ):
        if confidence < score:
            continue
        seed = crc32(f"{series[0]}/{series[1]}/{int(ident)}".encode())
        color = tuple(100 + (seed >> offset) % 156 for offset in (0, 8, 16))
        marks.append(
            _mark(
                box.tolist(),
                f"ID {int(ident)} {ORIGINS[int(origin)]}",
                (color[0], color[1], color[2]),
                dashed=origin != 0,
            )
        )
    return marks


def _detections(predictions: Predictions, score: float) -> list[BoxMark]:
    return [
        _mark(box.tolist(), f"{float(confidence):.2f}", (0, 190, 255))
        for box, confidence in zip(
            predictions.boxes_xyxy, predictions.scores, strict=True
        )
        if confidence >= score
    ]


@dataclass(frozen=True)
class Panel:
    name: str
    note: str
    marks: Sequence[BoxMark]


def panels(
    reference: Sequence[BoxMark],
    *,
    scoring_frame: bool,
    control_name: str,
    control: Predictions | None,
    score: float,
    temporal_name: str | None = None,
    output: StepOutput | None = None,
    series: tuple[str, str],
) -> list[Panel]:
    result = [
        Panel(
            "Pseudo-reference",
            "scored" if scoring_frame else "projection only (unscored)",
            reference,
        ),
        Panel(
            control_name,
            "predictions unavailable on this source frame"
            if control is None
            else f"score >= {score:.2f}",
            () if control is None else _detections(control, score),
        ),
    ]
    if temporal_name is not None:
        result.extend(_native_panels(temporal_name, output, series, score))
    return result


def _native_panels(
    name: str,
    output: StepOutput | None,
    series: tuple[str, str],
    score: float,
) -> list[Panel]:
    raw, tracks = [], []
    if output is not None:
        raw = [
            _mark(
                box.tolist(),
                f"{'D' if kind == 0 else 'T'} {float(confidence):.2f}",
                (0, 205, 255) if kind == 0 else (255, 190, 40),
            )
            for box, confidence, kind in zip(
                output.raw.boxes_xyxy,
                output.raw.scores,
                output.raw.query_kind,
                strict=True,
            )
            if confidence >= score
        ]
        tracks = track_marks(output.tracks, series, score)
    missing = "no native output for this source frame"
    return [
        Panel(
            f"{name} raw",
            missing if output is None else "D detection query, T tracking query",
            raw,
        ),
        Panel(
            f"{name} tracks",
            missing if output is None else "camera-local ID, dashed = non-observation",
            tracks,
        ),
    ]


def _paint(image: NDArray[np.uint8], panel: Panel, title: str) -> NDArray[np.uint8]:
    height, width = image.shape[:2]
    canvas = cv2.resize(image, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
    h, w = canvas.shape[:2]
    for mark in panel.marks:
        x0, y0, x1, y1 = mark.xyxy
        if x1 < 0 or x0 >= width or y1 < 0 or y0 >= height:
            continue
        left, right = max(0, x0 // 2), min(w - 1, x1 // 2)
        top, bottom = max(0, y0 // 2), min(h - 1, y1 // 2)
        if mark.dashed:
            for x in range(left, right, 10):
                for y in (top, bottom):
                    cv2.line(canvas, (x, y), (min(x + 5, right), y), mark.color, 2)
            for y in range(top, bottom, 10):
                for x in (left, right):
                    cv2.line(canvas, (x, y), (x, min(y + 5, bottom)), mark.color, 2)
        else:
            cv2.rectangle(canvas, (left, top), (right, bottom), mark.color, 2)
        label_xy = (left, max(69, top - 2))
        cv2.putText(
            canvas, mark.label, label_xy, cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3
        )
        cv2.putText(
            canvas, mark.label, label_xy, cv2.FONT_HERSHEY_SIMPLEX, 0.44, mark.color, 1
        )
    cv2.rectangle(canvas, (0, 0), (w - 1, 56), (20, 21, 25), -1)
    cv2.putText(
        canvas,
        f"{title} | {panel.name}",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        panel.note,
        (12, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.51,
        (200, 214, 224),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _reference_window(
    cohort: Path,
    series: MediaSeries,
    frames: range,
) -> tuple[dict[int, list[BoxMark]], dict[str, Any]]:
    manifest = load_manifest(cohort, expected_sha256=EVALUATION_SHA256)
    (clip,) = [row for row in manifest["clips"] if row["clip_id"] == series.clip_id]
    view = clip["camera_ids"].index(series.camera_id)
    pin = clip["pseudo_ground_truth"]
    with np.load(pinned_file(cohort, pin), allow_pickle=False) as data:
        ids, boxes = data["player_ids"], data["boxes_xyxy"]
        valid = data["box_reasons"] == BoxQuality.ELIGIBLE
        shape = (len(ids), len(clip["camera_ids"]), series.frame_count)
        if (
            ids.tolist() != clip["player_ids"]
            or data["camera_ids"].tolist() != clip["camera_ids"]
            or valid.shape != shape
            or boxes.shape != (*shape, 4)
        ):
            raise ValueError("Pseudo-reference axes differ from the video window")
        marks = {
            frame: [
                _mark(box.tolist(), f"Player {int(ident)}", (126, 230, 90))
                for ident, box in zip(
                    ids[valid[:, view, frame]],
                    boxes[valid[:, view, frame], view, frame],
                    strict=True,
                )
            ]
            for frame in frames
        }
    return marks, pin


def _native(
    path: Path, series: MediaSeries, frames: range
) -> tuple[str, dict[int, StepOutput], dict[str, str]]:
    receipt = read_receipt(path)
    plan = receipt["input"]
    if plan["source"] != {"id": SOURCE_ID, "manifest_sha256": SOURCE_SHA256}:
        raise ValueError("Native video inputs differ from the pinned source")
    (entry,) = [
        row
        for row in plan["series"]
        if (row["clip_id"], row["camera_id"]) == (series.clip_id, series.camera_id)
    ]
    inputs = series.inputs(plan["nominal_stride"])
    if (
        entry["media"] != dict(series.media_pin)
        or entry["requested_source_frames"] != list(inputs)
        or entry["scoring_source_frames"] != list(series.score_frames)
    ):
        raise ValueError("Native frame keys or media differ from the comparison inputs")
    observed = {
        key.source_frame: step
        for key, _, step in read_sidecar(
            path,
            receipt,
            selected={series.key(frame) for frame in frames},
        )
    }
    if observed.keys() != set(frames).intersection(inputs):
        raise ValueError("Native sidecar is missing a consumed review frame")
    return (
        receipt["settings"]["condition"],
        observed,
        {
            "receipt_sha256": dual_sha256(path / "receipt.json"),
            "sidecar_sha256": receipt["rows"]["sha256"],
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "source", "artifacts", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--clip", choices=CLIP_FRAMES, required=True)
    parser.add_argument("--camera", choices=CAMERAS)
    parser.add_argument("--center", type=int, help="Zero-based source frame")
    parser.add_argument("--radius", type=int, default=12)
    parser.add_argument("--control", default="dino-swin-l/trt16")
    parser.add_argument("--codino", type=Path)
    parser.add_argument(
        "--sequence",
        type=Path,
        action="append",
        default=[],
        help="Temporal condition sequence directory. Repeat to compare conditions.",
    )
    args = parser.parse_args()
    if args.camera is not None and args.center is not None:
        camera, center = args.camera, args.center
    elif args.camera is None and args.center is None and args.clip in FOCUS:
        camera, center = FOCUS[args.clip]
    else:
        parser.error("Choose both --camera and --center for a custom window")
    if args.radius < 1 or args.output.suffix != ".mp4":
        parser.error("Provide a positive radius and an .mp4 output")
    receipt_path = args.output.with_suffix(".json")
    for dest in (args.output, receipt_path):
        if dest.exists():
            raise FileExistsError(dest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    (series,) = [
        item
        for item in open_series(args.cohort, args.source)
        if (item.clip_id, item.camera_id) == (f"video_000/clip_{args.clip}", camera)
    ]
    frames = range(center - args.radius, center + args.radius + 1)
    if frames.start < 0 or frames.stop > series.frame_count:
        parser.error("The requested focus interval exceeds the source video")
    reference = load_reference_frames(args.cohort, expected_sha256=EVALUATION_SHA256)
    model, backend = args.control.split("/")
    control = open_baseline(
        model,
        backend,
        set(reference),
        args.artifacts,
        codino=args.codino,
    )
    projections, ref_pin = _reference_window(args.cohort, series, frames)
    native = [_native(path, series, frames) for path in args.sequence]
    if len({name for name, _, _ in native}) != len(native):
        raise ValueError("Each overlay needs a distinct temporal condition")
    fps = Fraction(FPS_NUMERATOR, FPS_DENOMINATOR * PLAYBACK_DIVISOR)
    width, height = series.size_wh
    out_hw = (width, (height // 2) * (1 + len(native)))
    scoring = set(series.score_frames)
    missing = []
    with TemporaryDirectory(prefix=".overlay-", dir=args.output.parent) as tmp:
        video, log = Path(tmp) / "preview.mp4", Path(tmp) / "ffmpeg.log"
        with (
            log.open("wb") as errors,
            subprocess.Popen(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "bgr24",
                    "-video_size",
                    f"{out_hw[0]}x{out_hw[1]}",
                    "-framerate",
                    str(fps),
                    "-i",
                    "-",
                    "-an",
                    "-threads",
                    "1",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(video),
                ],
                stdin=subprocess.PIPE,
                stderr=errors,
            ) as encoder,
        ):
            assert encoder.stdin is not None
            for frame, image in decode_frames(series, frames):
                key = series.key(frame)
                predicted = control.predictions.get(key)
                if predicted is None:
                    missing.append(frame)
                layers = panels(
                    projections[frame],
                    scoring_frame=frame in scoring,
                    control_name=args.control,
                    control=predicted,
                    score=COMMON_SCORE,
                    series=(series.clip_id, series.camera_id),
                )
                for name, outputs, _ in native:
                    layers.extend(
                        _native_panels(
                            name,
                            outputs.get(frame),
                            (series.clip_id, series.camera_id),
                            COMMON_SCORE,
                        )
                    )
                title = f"{args.clip}/{camera} | f{frame:04} | {frame * FPS_DENOMINATOR / FPS_NUMERATOR:.3f}s"
                images = [_paint(image, layer, title) for layer in layers]
                encoded = np.vstack(
                    [np.hstack(images[i : i + 2]) for i in range(0, len(images), 2)]
                )
                encoder.stdin.write(encoded.tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError(log.read_text(errors="replace"))
        video.rename(args.output)
    temporal = [{"condition": name, **pin} for name, _, pin in native]
    write_json_atomic(
        receipt_path,
        {
            "clip_id": series.clip_id,
            "camera_id": camera,
            "center": center,
            "source_frame_start": frames.start,
            "source_frame_stop_exclusive": frames.stop,
            "source_fps": [FPS_NUMERATOR, FPS_DENOMINATOR],
            "playback_fps": [fps.numerator, fps.denominator],
            "media": dict(series.media_pin),
            "evaluation_sha256": EVALUATION_SHA256,
            "source_manifest_sha256": SOURCE_SHA256,
            "reference": ref_pin,
            "control": args.control,
            "predictions": control.evidence["predictions"],
            "no_archived_control_prediction": missing,
            "temporal": temporal[0] if len(temporal) == 1 else None,
            "temporal_conditions": temporal,
            "score_floor_inclusive": COMMON_SCORE,
            "video_sha256": dual_sha256(args.output),
        },
    )


if __name__ == "__main__":
    main()

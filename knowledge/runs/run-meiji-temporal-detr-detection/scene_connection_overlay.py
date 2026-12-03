"""Render the accepted camera-local outputs against the archived standard route."""

from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from media_plan import MediaSeries, decode_frames
from protocol import EVALUATION_SHA256, FPS_DENOMINATOR, FPS_NUMERATOR
from render_overlay import (
    FOCUS,
    PLAYBACK_DIVISOR,
    Panel,
    _mark,
    _paint,
    _reference_window,
)

from src.tennis_scene.evaluation.player_pose.bundle import load_reference_frames
from src.tennis_scene.evaluation.player_pose.scoring import (
    _match_candidates,
    pairwise_iou,
)
from src.tennis_scene.pipeline.components.people.person_tracking import (
    PersonTrackingOutput,
)
from src.tennis_scene.pipeline.components.people.player_selection import (
    PlayerSelectionOutput,
)
from src.utils.checksum import dual_sha256


def render_comparison(
    cohort: Path,
    series: MediaSeries,
    methods: dict[str, tuple[PersonTrackingOutput, PlayerSelectionOutput]],
    output: Path,
) -> dict[str, Any]:
    clip = series.clip_id.rsplit("_", 1)[1]
    camera, center = FOCUS[clip]
    if series.camera_id != camera:
        raise ValueError("Saved crossing window is for a different camera")
    frames = range(center - 12, center + 13)
    projected, pin = _reference_window(cohort, series, frames)
    references = load_reference_frames(cohort, expected_sha256=EVALUATION_SHA256)
    titles = {
        "standard": "DINO TRT16 + StrongSORT++",
        "decoder-retracked": "TAQ decoder 0.80 + StrongSORT++",
        "native-ids": "TAQ native IDs + ViTPose/CLIP",
    }
    video = output / f"{clip}-{camera}.mp4"
    poster = output / f"{clip}-{camera}-f{center}.jpg"
    fps = Fraction(FPS_NUMERATOR, FPS_DENOMINATOR * PLAYBACK_DIVISOR)
    summaries = {}
    width, height = series.size_wh
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{width}x{height}",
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
    ]
    with (
        (output / "ffmpeg.log").open("wb") as errors,
        subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stderr=errors,
        ) as encoder,
    ):
        assert encoder.stdin is not None
        for frame, image in decode_frames(series, frames):
            score_reference = references.get(series.key(frame))
            frame_notes = {
                "eligible_scored_players": None
                if score_reference is None
                else score_reference.player_ids.tolist(),
                "methods": {},
            }
            layers = [
                Panel(
                    "Pseudo-reference",
                    "Quality mask | scored frame"
                    if score_reference is not None
                    else "Projection for review",
                    projected[frame],
                )
            ]
            for name, (tracks, selection) in methods.items():
                observed = np.flatnonzero(tracks.observed[:, frame])
                kept = selection.selected[observed, frame]
                boxes = tracks.boxes_xyxy[observed, frame]
                ids = tracks.track_ids[observed]
                matches = None
                if score_reference is not None:
                    ref, found = _match_candidates(
                        pairwise_iou(score_reference.boxes_xyxy, boxes), 0.50
                    )
                    matches = {
                        str(player): int(ident)
                        for player, ident in zip(
                            score_reference.player_ids[ref], ids[found], strict=True
                        )
                    }
                frame_notes["methods"][name] = {
                    "observed_ids": ids.tolist(),
                    "selected_ids": ids[kept].tolist(),
                    "distinct_matches_at_iou_0_50": matches,
                }
                layers.append(
                    Panel(
                        titles[name],
                        "Green: retained by court selection | Grey: other observations",
                        [
                            _mark(
                                box.tolist(),
                                f"ID {ident}",
                                (125, 235, 90) if selected else (190, 190, 190),
                            )
                            for box, ident, selected in zip(
                                boxes, ids, kept, strict=True
                            )
                        ],
                    )
                )
            summaries[str(frame)] = frame_notes
            title = f"{clip}/{camera} | f{frame:04d} | {frame * FPS_DENOMINATOR / FPS_NUMERATOR:.3f}s"
            panels = [_paint(image, layer, title) for layer in layers]
            encoded = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
            encoder.stdin.write(encoded.tobytes())
            if frame == center and not cv2.imwrite(str(poster), encoded):
                raise RuntimeError("Could not save the crossing review image")
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed; see ffmpeg.log")
    if tuple(map(int, summaries)) != tuple(frames):
        raise ValueError("Comparison overlay did not preserve the full window")
    return {
        "center_frame": center,
        "frames": summaries,
        "pseudo_reference": pin,
        "video": {"path": video.name, "sha256": dual_sha256(video)},
        "poster": {"path": poster.name, "sha256": dual_sha256(poster)},
        "playback_fps": [fps.numerator, fps.denominator],
    }

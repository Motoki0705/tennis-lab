"""Recordings whose pictures say which frame and which moment they show.

Every picture carries two binary numbers as rows of black and white blocks: the
frame number inside its own recording (upper row) and the shared time in
hundredths of a second (lower row). A browser test can therefore read from the
pixels alone whether the page shows the frame it claims, and whether several
cameras show one moment. The sound contains the hits of ``record_hits``.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from tests.support.tennis_scene.human_annotation.audio_sync_inputs import (
    SAMPLE_RATE,
    record_hits,
)

FPS = Fraction(60000, 1001)
WIDTH, HEIGHT = 320, 180
BITS, BLOCK, LEFT = 12, 24, 16
ROWS = {"frame": 30, "moment": 110}  # top of each row of blocks


def _picture(frame: int, moment: int) -> np.ndarray:
    image: np.ndarray = np.full((HEIGHT, WIDTH, 3), 90, dtype=np.uint8)
    for number, top in ((frame, ROWS["frame"]), (moment, ROWS["moment"])):
        for bit in range(BITS):
            value = 235 if number >> (BITS - 1 - bit) & 1 else 16
            left = LEFT + bit * BLOCK
            image[top : top + 2 * BLOCK, left : left + BLOCK] = value
    return image


def read_number(image: np.ndarray, row: str) -> int:
    """The number a decoded picture carries in one row."""
    middle = image[ROWS[row] + BLOCK, LEFT + BLOCK // 2 :: BLOCK, 1][:BITS]
    return int("".join("1" if value > 128 else "0" for value in middle), 2)


def write_recording(
    path: Path, *, start_sec: float, duration_sec: float, rng: np.random.Generator
) -> None:
    """Record the shared interval from ``start_sec`` like a camera with a microphone."""
    samples = record_hits(rng, start_sec=start_sec, duration_sec=duration_sec)
    with av.open(str(path), mode="w") as container:
        video = container.add_stream(
            "libx264", rate=FPS, options={"preset": "ultrafast", "crf": "26", "g": "60"}
        )
        video.width, video.height, video.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        audio = container.add_stream("aac", rate=48000, layout="mono")
        sound = av.AudioFrame.from_ndarray(samples[None, :], format="flt", layout="mono")
        sound.sample_rate = SAMPLE_RATE
        for frame in range(round(duration_sec * FPS)):
            moment = round((start_sec + float(frame / FPS)) * 100)
            picture = av.VideoFrame.from_ndarray(
                _picture(frame, max(moment, 0)), format="rgb24"
            )
            container.mux(video.encode(picture))
        container.mux(video.encode(None))
        for piece in av.AudioResampler(format="fltp", layout="mono", rate=48000).resample(
            sound
        ):
            container.mux(audio.encode(piece))
        container.mux(audio.encode(None))

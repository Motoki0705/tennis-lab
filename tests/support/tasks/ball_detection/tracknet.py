"""A small TrackNet release with native JPEGs and CSV labels."""

from pathlib import Path

import cv2
import numpy as np

TRACKNET_SIZE = (64, 48)

# (visibility, x, y, status) per TrackNet frame.
TRACKNET_ROWS = [
    ("1", 10, 12, "0"),
    ("2", 20, 14, "1"),
    ("0", 0, 0, ""),
    ("3", 30, 16, "2"),
]


def tracknet_pixels(index: int) -> np.ndarray:
    width, height = TRACKNET_SIZE
    image: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)
    image[..., 1] = 30 * index
    image[5:15, 5 + 4 * index : 15 + 4 * index] = 240
    return image


def write_tracknet(
    root: Path, games: tuple[str, ...] = ("game1", "game2", "game3")
) -> None:
    for game in games:
        clip = root / game / "Clip1"
        clip.mkdir(parents=True)
        lines = ["file name,visibility,x-coordinate,y-coordinate,status"]
        for index, (visibility, x, y, status) in enumerate(TRACKNET_ROWS):
            name = f"{index:04d}.jpg"
            cv2.imwrite(str(clip / name), tracknet_pixels(index))
            lines.append(f"{name},{visibility},{x},{y},{status}")
        (clip / "Label.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

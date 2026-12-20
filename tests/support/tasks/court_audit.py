from __future__ import annotations

from pathlib import Path

from PIL import Image


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    checkpoint = tmp_path / "weights.ckpt"
    checkpoint.write_bytes(b"mock checkpoint")
    photo = tmp_path / "photo.png"
    Image.new("RGB", (12, 8)).save(photo)
    return checkpoint, photo, tmp_path / "output" / "audit"

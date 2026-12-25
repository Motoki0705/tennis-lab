"""Camera offsets measured before annotation and stored with a match.

Either the GoPro Lab recording app or the SD card import writes them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from src.tennis_scene.human_annotation.project import ClipSource

CAPTURE_FILENAME = "capture.json"
CAPTURE_AUTHOR = "gopro-lab"
IMPORT_AUTHOR = "tennis-lab-card-import"


@dataclass(frozen=True)
class CaptureSync:
    """Offsets by camera ID: seconds into each video at the shared time zero."""

    offsets_sec: Mapping[str, float]
    method: str
    confident: bool
    note: str


def read_capture_sync(
    match_root: Path, sources: Sequence[ClipSource]
) -> CaptureSync | None:
    """Return the stored measurement, or None for a match without one.

    The measurement only applies to the exact videos it was made from, so a file
    that is present but does not describe these sources is an error.
    """
    path = match_root / CAPTURE_FILENAME
    if not path.exists():
        return None
    document = json.loads(path.read_text(encoding="utf-8"))
    header = (document.get("schema_version"), document.get("created_by"))
    if header not in ((1, CAPTURE_AUTHOR), (1, IMPORT_AUTHOR)):
        raise ValueError(f"{path}: 対応していない撮影記録です: {header}")
    cameras = {camera["camera_id"]: camera for camera in document["cameras"]}
    if set(cameras) != {source.camera_id for source in sources} or len(cameras) != len(
        document["cameras"]
    ):
        raise ValueError(f"{path}: 撮影記録と元動画のカメラが一致しません")
    offsets: dict[str, float] = {}
    for source in sources:
        camera = cameras[source.camera_id]
        size = source.path.stat().st_size
        if camera["size"] != size:
            raise ValueError(
                f"{path}: {source.camera_id} の動画が撮影記録と違います"
                f"（記録 {camera['size']} バイト、実際 {size} バイト）"
            )
        offset = float(camera["offset_sec"])
        if not math.isfinite(offset) or offset < 0:
            raise ValueError(f"{path}: {source.camera_id} の時差が不正です: {offset}")
        offsets[source.camera_id] = offset
    sync = document["sync"]
    if not isinstance(sync["ok"], bool):
        raise ValueError(f"{path}: sync.ok は true か false で指定してください")
    return CaptureSync(offsets, str(sync["method"]), sync["ok"], str(sync["note"]))


__all__ = [
    "CAPTURE_AUTHOR",
    "CAPTURE_FILENAME",
    "IMPORT_AUTHOR",
    "CaptureSync",
    "read_capture_sync",
]

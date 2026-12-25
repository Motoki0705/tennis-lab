"""Where cards come from: folders, or card readers of the Windows host."""

from __future__ import annotations

import re
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

from src.tennis_scene.card_import.importer import Card
from src.tennis_scene.card_import.windows import WindowsDrives, WindowsMedia
from src.utils.video.gopro import LocalMedia

_WINDOWS_PATH = re.compile(r"[A-Za-z]:\\")
_POLL_SEC = 2.0


def folder_cards(folders: Sequence[str], drives: WindowsDrives) -> Iterator[Card]:
    """Treat each folder like one card. ``C:\\...`` names a Windows folder."""
    for folder in folders:
        if _WINDOWS_PATH.match(folder):
            yield Card(folder, tuple(drives.videos(folder)))
            continue
        videos = sorted(Path(folder).glob("*.[Mm][Pp]4"))
        if not videos:
            raise FileNotFoundError(f"動画がありません: {folder}")
        yield Card(folder, tuple(LocalMedia(path) for path in videos))


def _card_videos(drives: WindowsDrives, root: str) -> tuple[WindowsMedia, ...]:
    return tuple(
        video
        for folder in drives.folders(f"{root}DCIM")
        for video in drives.videos(folder)
    )


def inserted_cards(drives: WindowsDrives) -> Iterator[Card]:
    """Yield each card that is put into a reader, for as long as it takes."""
    seen: dict[str, tuple[tuple[str, int], ...]] = {}
    while True:
        roots = drives.cards()
        for gone in set(seen) - set(roots):
            del seen[gone]  # The same card counts as new when it comes back.
        for root in roots:
            try:
                videos = _card_videos(drives, root)
            except OSError:
                continue  # Pulled out, or still being mounted: look again.
            contents = tuple((video.path, video.size) for video in videos)
            if seen.get(root) != contents:
                seen[root] = contents
                yield Card(f"{root} のカード", videos)
        time.sleep(_POLL_SEC)


__all__ = ["folder_cards", "inserted_cards"]

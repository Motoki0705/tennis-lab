"""Find the recordings on a card and those of other cameras from the same match."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from src.utils.video.gopro import Chapter, MediaSource, Mp4LayoutError, read_chapter

_NAME = re.compile(r"G(?:OPR|P(\d\d))(\d{4})\.MP4", re.IGNORECASE)
# File times are whole seconds; a following chapter starts when the last one ends.
_CHAPTER_GAP_SEC = 3.0
# The camera starts a new file just after 4,000 MB: 14 real chapters had 4,000.4
# to 4,005.5 MB. A last chapter of that size has most likely lost its
# continuation.
_FULL_CHAPTER_BYTES = 4_000_000_000
_SAME_MATCH_OVERLAP = 0.5


@dataclass(frozen=True)
class Recording:
    """All chapters from one press of the shutter, on that camera's clock."""

    number: int
    chapters: tuple[Chapter, ...]
    continued: bool  # A further chapter should exist but was not found.

    @property
    def camera_mark(self) -> str:
        mark: str = self.chapters[0].camera_mark
        return mark

    @property
    def started(self) -> datetime:
        # The camera stores its local clock without a time zone.
        created: datetime = self.chapters[0].created
        return created.replace(tzinfo=None)

    @property
    def duration_sec(self) -> float:
        return float(sum(chapter.duration_sec for chapter in self.chapters))

    @property
    def stopped(self) -> datetime:
        return self.started + timedelta(seconds=self.duration_sec)

    @property
    def size(self) -> int:
        return sum(chapter.size for chapter in self.chapters)

    def describe(self) -> str:
        minutes, seconds = divmod(round(self.duration_sec), 60)
        text = (
            f"{self.started:%m/%d %H:%M:%S} から {minutes}分{seconds:02d}秒"
            f"（{self.number:04d}番・{len(self.chapters)}ファイル・{self.size / 1e9:.1f}GB）"
        )
        return text + (" ※続きのファイルが見つかりません" if self.continued else "")


@dataclass(frozen=True)
class CardContents:
    recordings: tuple[Recording, ...]  # Newest first.
    problems: tuple[str, ...]  # Files that belong to no complete recording.


def find_recordings(sources: Iterable[MediaSource]) -> CardContents:
    """Group the files of a card into recordings.

    A card that was moved between cameras can hold chapters of different
    recordings under one number, so the camera and the times decide, not names.
    """
    groups: dict[tuple[str, int], dict[int, Chapter]] = defaultdict(dict)
    problems = []
    for source in sources:
        match = _NAME.fullmatch(source.name)
        if match is None:
            continue
        try:
            chapter = read_chapter(source)
        except Mp4LayoutError as error:
            problems.append(str(error))
            continue
        index = int(match[1]) if match[1] else 0
        key = chapter.camera_mark, int(match[2])
        if index in groups[key]:
            raise ValueError(f"{source.name}: 同じファイルが2つあります")
        groups[key][index] = chapter
    recordings = []
    for (_, number), found in groups.items():
        chain: list[Chapter] = []
        if 0 in found:
            expected = found[0].created
            while len(chain) in found:
                chapter = found[len(chain)]
                if abs(
                    (chapter.created - expected).total_seconds()
                ) > _CHAPTER_GAP_SEC * (1 + len(chain)):
                    break
                chain.append(chapter)
                expected += timedelta(seconds=chapter.duration_sec)
            recordings.append(
                Recording(number, tuple(chain), chain[-1].size >= _FULL_CHAPTER_BYTES)
            )
        problems += [
            f"{chapter.source.name}: 最初のファイルが見つかりません"
            for index, chapter in sorted(found.items())
            if index >= len(chain)
        ]
    recordings.sort(key=lambda recording: recording.started, reverse=True)
    return CardContents(tuple(recordings), tuple(problems))


def same_match(
    recordings: Sequence[Recording], started: datetime, duration_sec: float
) -> list[Recording]:
    """Recordings that run for at least half of the shorter time together."""
    stopped = started + timedelta(seconds=duration_sec)
    return [
        recording
        for recording in recordings
        if (
            min(recording.stopped, stopped) - max(recording.started, started)
        ).total_seconds()
        >= _SAME_MATCH_OVERLAP * min(recording.duration_sec, duration_sec)
    ]


__all__ = ["CardContents", "Recording", "find_recordings", "same_match"]

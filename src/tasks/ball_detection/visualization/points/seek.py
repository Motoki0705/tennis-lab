"""Read-through seek cache, separate from both export and annotation storage."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from bisect import bisect_left, bisect_right
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from typing import BinaryIO

import av

from .media import Movie

LOG = logging.getLogger(__name__)


class SeekIndex:
    """One transient JPEG spool per loaded movie. Serve only verified frame numbers."""

    def __init__(
        self, movie: Movie, stored: Collection[int], *, limit: int = 2 * 1024**3
    ) -> None:
        self.movie = movie
        self.stored = stored
        self.limit = limit
        self.offsets: dict[int, tuple[int, int]] = {}
        self.stream: BinaryIO | None = None
        self.lock = Lock()
        self.processed = len(stored)
        self.error = ""

    def get(self, frame: int) -> bytes | None:
        with self.lock:
            location = self.offsets.get(frame)
            stream = self.stream
        if location is None or stream is None:
            return None
        offset, size = location
        data = os.pread(stream.fileno(), size, offset)
        if len(data) != size:
            raise OSError("一時画像の読み込みが途中で止まりました")
        return data

    def status(self) -> dict[str, int | str]:
        return dict(
            processed=self.processed, total=len(self.movie.pts), error=self.error
        )

    def ranges(self, focus: int) -> list[tuple[int, int]]:
        """Rank unsaved spans by proximity to a clip edge, then to the current view."""
        pts = self.movie.pts
        seconds = round(4 / self.movie.time_base)
        hot = []
        cold = []
        i = 0
        while i < len(pts):
            if i in self.stored or i in self.offsets:
                i += 1
                continue
            start = i
            while i < len(pts) and i not in self.stored and i not in self.offsets:
                i += 1
            left = bisect_right(pts, pts[start] + seconds, start, i) if start else start
            right = (
                bisect_left(pts, pts[i - 1] - seconds, left, i) if i < len(pts) else i
            )
            if start < left:
                hot.append((start, left))
            if right < i:
                hot.append((right, i))
            if left < right:
                cold.append((left, right))

        def distance(span: tuple[int, int]) -> int:
            return min(abs(focus - span[0]), abs(focus - span[1]))

        return sorted(hot, key=distance) + sorted(cold, key=distance)

    def build(self, stop: Event, focus: int = 0) -> None:
        """Single writer. Never queue speculative seeks behind the foreground decoder."""
        movie = self.movie
        if self.error or self.processed == len(movie.pts) or stop.is_set():
            return
        try:
            movie.check()
            if self.stream is None:
                self.stream = tempfile.TemporaryFile(mode="w+b", buffering=0)  # noqa: SIM115 - retained for cached reads
            stream = self.stream
            with av.open(str(movie.path)) as reader:
                source = reader.streams.video[0]
                source.thread_count = 2
                source.thread_type = "AUTO"
                for start, end in self.ranges(focus):
                    if stop.is_set():
                        return
                    reader.seek(movie.pts[start], stream=source, backward=True)
                    i = start
                    for image in reader.decode(source):
                        if stop.is_set():
                            return
                        if image.pts is None:
                            raise ValueError("元動画の時刻がありません")
                        if image.pts < movie.pts[i]:
                            continue
                        if image.pts != movie.pts[i]:
                            raise ValueError(
                                f"元動画と一時画像の時刻が一致しません f{i}"
                            )
                        if i == start or i % 128 == 0:
                            movie.check()
                            if shutil.disk_usage(tempfile.gettempdir()).free < 1024**3:
                                raise ValueError(
                                    "一時ディスクの空き容量が不足しています"
                                )
                        jpeg = movie.encode(image)
                        offset = stream.tell()
                        if offset + len(jpeg) > self.limit:
                            raise ValueError("一時画像の容量上限に達しました")
                        if stream.write(jpeg) != len(jpeg):
                            raise OSError("一時画像を保存できません")
                        with self.lock:
                            self.offsets[i] = (offset, len(jpeg))
                        self.processed += 1
                        i += 1
                        if i == end:
                            break
                if self.processed != len(movie.pts):
                    raise ValueError("元動画の終端まで読み取れません")
        except (OSError, ValueError, IndexError) as exc:
            self.error = str(exc)
            LOG.warning("Seek cache stopped for %s: %s", movie.path.name, exc)


class SeekWorker:
    """Only one background decode per editor, with the last opened video first."""

    def __init__(self) -> None:
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="point-preview"
        )
        self.lock = Lock()
        self.current: SeekIndex | None = None
        self.stop = Event()

    def focus(self, index: SeekIndex | None, frame: int = 0) -> None:
        with self.lock:
            if index is self.current:
                return
            self.stop.set()
            self.stop = Event()
            self.current = index
            if index is not None:
                self.pool.submit(index.build, self.stop, frame)

    def close(self) -> None:
        self.focus(None)
        self.pool.shutdown(cancel_futures=True)

"""Bind every old clip to a recording, keeping the source and preview clocks distinct."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from threading import Event
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from src.tasks.ball_detection.data.datasets.contracts import WebClip, WebFrame
from src.tasks.ball_detection.data.datasets.reader import BallDataset, CameraClip

from .media import Movie
from .seek import SeekIndex


class Incoming(BaseModel):
    """A candidate from a new source. Both frame endpoints are inclusive."""

    model_config = ConfigDict(extra="forbid", strict=True)
    recording: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    title: str = Field(min_length=1)
    split: Literal["train", "val", "test"]
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    start: int = Field(ge=0)
    end: int = Field(ge=0)


@dataclass(frozen=True)
class Entry:
    key: str
    recording: str
    title: str
    split: str
    digest: str | None
    priority: bool
    new: Incoming | None = None


class Catalog:
    def __init__(self, data: Path, root: Path) -> None:
        self.store = BallDataset(data, "web")
        self.entries: dict[str, Entry] = {}
        self.groups: dict[str, list[Entry]] = defaultdict(list)
        self.identities: dict[str, str] = {}
        self.sources = root / "sources"
        index = root / "source-index.json"
        hashes: dict[str, str] = {}
        if index.is_file():
            hashes = json.loads(index.read_text())
        priority = set()
        report = root / "priority.csv"
        if report.is_file():
            with report.open(encoding="utf-8-sig") as handle:
                rows = {
                    r["clip_id"]: r["multiple_intervals"]
                    for r in csv.DictReader(handle)
                }
            if set(rows) != {c.clip_id for c in self.store.clips}:
                raise ValueError("priority.csv のクリップ一覧が web と一致しません")
            priority = {k for k, v in rows.items() if v == "both"}
        for c in self.store.clips:
            assert isinstance(c, WebClip)
            digest = hashes.get(c.recording_id, c.source_media_sha256)
            if c.source_media_sha256 and c.source_media_sha256 != digest:
                raise ValueError(f"元動画のハッシュ記録が矛盾しています {c.clip_id}")
            self._add(
                Entry(
                    c.clip_id,
                    c.recording_id,
                    c.title,
                    self.store.split_of(c.clip_id),
                    digest,
                    c.clip_id in priority,
                )
            )
        inbox = root / "incoming.json"
        if inbox.is_file():
            for item in TypeAdapter(list[Incoming]).validate_json(inbox.read_bytes()):
                if item.end < item.start:
                    raise ValueError("候補の終了が開始より前です")
                key = f"incoming/{item.recording}__{item.start}-{item.end}"
                self._add(
                    Entry(
                        key,
                        item.recording,
                        item.title,
                        item.split,
                        item.sha256,
                        False,
                        item,
                    )
                )

    def _add(self, entry: Entry) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", entry.recording):
            raise ValueError("動画IDをファイル名に使えません")
        if entry.key in self.entries:
            raise ValueError("重複した候補です")
        if entry.digest:
            if not re.fullmatch(r"[0-9a-f]{64}", entry.digest):
                raise ValueError("元動画のハッシュ形式が不正です")
            if (
                self.identities.setdefault(entry.digest, entry.recording)
                != entry.recording
            ):
                raise ValueError("同じ元動画に複数のID・splitを指定できません")
        group = self.groups[entry.recording]
        if group and (group[0].split, group[0].digest) != (entry.split, entry.digest):
            raise ValueError("同一元動画の split または SHA-256 が一致しません")
        self.entries[entry.key] = entry
        group.append(entry)


@dataclass
class Window:
    key: str
    first: int
    last: int
    target: tuple[int, int]
    old: CameraClip | None
    rows: list[WebFrame]

    @classmethod
    def read(cls, entry: Entry, store: BallDataset) -> Window:
        if c := entry.new:
            return cls(entry.key, c.start, c.end, (c.start, c.end), None, [])
        clip = store.read_clip(entry.key)
        rows = [r for r in clip.rows if isinstance(r, WebFrame)]
        targets = [r.frame_index for r in rows if r.is_target]
        if (
            len(rows) != len(clip)
            or not targets
            or targets != list(range(targets[0], targets[-1] + 1))
        ):
            raise ValueError("連続した注釈対象区間がありません")
        # In the last import, only the target's half-open bounds survived.
        first = rows[0].source_frame_index
        if first is None:
            match = re.search(r"__f(\d+)-(\d+)$", entry.key)
            if not match or int(match[2]) - int(match[1]) != len(targets):
                raise ValueError(
                    f"元フレームとクリップを対応付けられません {entry.key}"
                )
            first = int(match[1]) - targets[0]
        if first < 0:
            raise ValueError("先頭フレーム番号が不正です")
        return cls(
            entry.key,
            first,
            first + len(rows) - 1,
            (first + targets[0], first + targets[-1]),
            clip,
            rows,
        )

    def verify(self, movie: Movie) -> None:
        if self.last >= len(movie.pts):
            raise ValueError("候補が元動画の範囲外です")
        if not self.old:
            return
        c = self.old.metadata
        assert isinstance(c, WebClip)
        if c.native_size != movie.size:
            raise ValueError("元動画の解像度が一致しません")
        origin = movie.pts[self.first]
        for j, r in enumerate(self.rows):
            pts = movie.pts[self.first + j]
            if r.source_pts is not None:
                if (
                    r.source_frame_index != self.first + j
                    or not c.source_time_base
                    or pts * movie.time_base
                    != r.source_pts * Fraction(c.source_time_base)
                ):
                    raise ValueError(
                        f"元動画と記録の時刻にずれがあります f{self.first + j}"
                    )
            elif abs(
                (pts - origin) * movie.time_base
                - (r.pts - self.rows[0].pts) * self.old.time_base
            ) > min(self.old.time_base, Fraction(1, 4) / self.old.fps):
                # Legacy exports may round relative PTS to a 90 kHz clock.
                # Allow at most one tick and never as much as a frame.
                raise ValueError("元動画とクリップの相対時刻にずれがあります")


def reusable(row: WebFrame) -> bool:
    return (
        row.reviewed is True
        and row.presence != "unknown"
        and all(ball.kind != "unresolved" for ball in row.balls)
    )


class Recording:
    def __init__(self, catalog: Catalog, name: str, movie: Movie | None) -> None:
        entries = catalog.groups[name]
        self.name = name
        self.movie = movie
        self.windows = {e.key: Window.read(e, catalog.store) for e in entries}
        self.originals: dict[int, tuple[Window, WebFrame]] = {}
        for w in self.windows.values():
            if movie:
                w.verify(movie)
            for j, r in enumerate(w.rows):
                f = w.first + j
                previous = self.originals.get(f)
                if not previous or (reusable(r), r.is_target) > (
                    reusable(previous[1]),
                    previous[1].is_target,
                ):
                    self.originals[f] = w, r
        self.seek = SeekIndex(movie, self.originals) if movie else None
        if movie:
            self.size = movie.size
            self.time_base = movie.time_base
        else:
            old = next((w.old for w in self.windows.values() if w.old), None)
            self.size = old.metadata.native_size if old else (0, 0)
            self.time_base = old.time_base if old else Fraction(1)

    def missing(self, f: int) -> bool:
        source = self.originals.get(f)
        return source is None or not reusable(source[1])

    def image(self, f: int, window: Window, cancelled: Event | None = None) -> bytes:
        if self.movie:
            self.movie.check()
            if f in self.originals:
                window = self.originals[f][0]
        if window.old and window.first <= f <= window.last:
            jpeg: bytes = window.old[f - window.first].image.read_jpeg()
            return jpeg
        if self.movie and self.seek:
            cached = self.seek.get(f)
            if cached is not None:
                return cached
            return self.movie.jpeg(f, cancelled)
        raise ValueError("元動画が必要です")

    def payload(self, key: str) -> dict[str, Any]:
        w = self.windows[key]
        clip = w.old
        rate = float(clip.fps) if clip else 0.0
        if not rate and self.movie:
            t = self.movie.pts
            rate = (len(t) - 1) / float((t[-1] - t[0]) * self.time_base)
        evidence = []
        for f, (_source, row) in self.originals.items():
            if self.movie or w.first <= f <= w.last:
                evidence.append(
                    [
                        f,
                        reusable(row),
                        row.is_target,
                        [[b.kind, b.xy_native] for b in row.balls],
                    ]
                )
        return dict(
            first=w.first,
            last=w.last,
            target=w.target,
            source=bool(self.movie),
            fps=rate,
            size=self.size,
            rows=evidence,
            time_base=str(self.time_base),
            pts=self.movie.pts if self.movie else [r.pts for r in w.rows],
            windows=[
                [v.key, v.first, v.last, *v.target]
                for v in sorted(self.windows.values(), key=lambda w: w.first)
            ],
            cache=self.seek.status() if self.seek else None,
        )

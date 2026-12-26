"""Human decisions. A transaction covers all clips from the same recording."""

from __future__ import annotations

import fcntl
import math
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.utils.io import save_json_atomic

from .catalog import Catalog, Entry, Recording, Window

Index = Annotated[int, Field(ge=0)]
Key = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
Reason = Annotated[str, Field(max_length=500)]
Margin = Annotated[float, Field(ge=0, le=10, allow_inf_nan=False)]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Mark(Model):
    kind: Literal["observed", "out_of_frame", "no_active_ball", "occluded"]
    x: float | None = None
    y: float | None = None


class Point(Model):
    id: Key
    origin: str
    start: Index | None = None
    end: Index | None = None
    before: Margin = 1
    after: Margin = 1
    scene: Literal["match", "practice"] = "match"
    phase: Literal["draft", "confirmed", "held"] = "draft"
    note: Reason = ""
    marks: dict[str, Mark] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid(self) -> Point:
        if self.start is not None and self.end is not None and self.start > self.end:
            raise ValueError("終了は開始と同じか後のコマに指定してください")
        if self.phase == "confirmed" and (
            self.start is None or self.end is None or self.start == self.end
        ):
            raise ValueError("開始と終了を指定してください")
        if self.phase == "held" and not self.note.strip():
            raise ValueError("保留理由を入力してください")
        for k in self.marks:
            if (
                not k.isascii()
                or not k.isdigit()
                or k != str(int(k))
                or self.start is None
                or self.end is None
                or not self.start <= int(k) <= self.end
            ):
                raise ValueError("ポイント外に追加入力があります")
        return self

    def touches(self, window: Window) -> bool:
        return (
            self.start is not None
            and self.end is not None
            and self.start <= window.last
            and window.first <= self.end
        )


class Check(Model):
    status: Literal["unseen", "draft", "held", "done"] = "unseen"
    reason: Reason = ""
    cursor: Index | None = None
    selected: str | None = None


class Edit(Model):
    dataset: str
    revision: Index
    points: list[Point] = Field(max_length=500)
    check: Check


class Document(Model):
    dataset: str
    recording: str
    split: str
    source_sha256: str | None
    revision: Index = 0
    points: list[Point] = Field(default_factory=list)
    checks: dict[str, Check] = Field(default_factory=dict)
    boundaries: dict[str, dict[str, Any]] = Field(default_factory=dict)


def coverage(rec: Recording, p: Point) -> dict[str, Any]:
    """Use actual presentation timestamps for margins, including VFR."""
    assert rec.movie and p.start is not None and p.end is not None
    times = rec.movie.pts
    base = rec.movie.time_base
    first = bisect_left(times, times[p.start] - round(p.before / base))
    last = bisect_right(times, times[p.end] + round(p.after / base)) - 1
    needs = [
        f for f in range(p.start, p.end + 1) if rec.missing(f) and str(f) not in p.marks
    ]
    return dict(
        first=first,
        last=last,
        start=p.start,
        end=p.end,
        start_pts=times[p.start],
        end_pts=times[p.end],
        first_pts=times[first],
        last_pts=times[last],
        time_base=str(base),
        clips=[w.key for w in rec.windows.values() if p.touches(w)],
        pending=needs,
        annotation="pending" if needs else "complete",
    )


def validate_marks(p: Point, size: tuple[int, int]) -> None:
    for m in p.marks.values():
        if m.kind == "observed":
            if (
                m.x is None
                or m.y is None
                or not 0 <= m.x < size[0]
                or not 0 <= m.y < size[1]
                or not math.isfinite(m.x + m.y)
            ):
                raise ValueError("ボールの位置が映像の範囲外です")
        elif m.x is not None or m.y is not None:
            raise ValueError("位置を指定できない種別です")


def apply_edit(doc: Document, edit: Edit, rec: Recording, key: str) -> Document:
    window = rec.windows[key]
    old = {p.id: p for p in doc.points}
    points = {p.id: p for p in edit.points}
    if len(points) != len(edit.points):
        raise ValueError("ポイントIDが重複しています")
    if edit.check.cursor is not None:
        cursor = edit.check.cursor
        if (
            rec.movie
            and cursor >= len(rec.movie.pts)
            or (not rec.movie and not window.first <= cursor <= window.last)
        ):
            raise ValueError("再開位置が範囲外です")
    changed = {k for k in old.keys() | points.keys() if old.get(k) != points.get(k)}
    for pid in changed:
        previous = old.get(pid)
        p = points.get(pid)
        if (
            previous
            and previous.origin != key
            and (
                not previous.touches(window)
                or p is None
                or previous.model_dump(exclude={"marks"})
                != p.model_dump(exclude={"marks"})
            )
        ):
            raise ValueError(
                "共有ポイントの境界の編集・削除は作成元のクリップで行ってください"
            )
        if p is None:
            continue
        if p.origin != (previous.origin if previous else key):
            raise ValueError("元のクリップIDが一致しません")
        if rec.movie:
            if any(f is not None and f >= len(rec.movie.pts) for f in (p.start, p.end)):
                raise ValueError("元動画の範囲外です")
        elif p.phase == "confirmed" or p.marks:
            raise ValueError("確定・追加注釈には元動画の照合が必要です")
        elif any(
            f is not None and not window.first <= f <= window.last
            for f in (p.start, p.end)
        ):
            raise ValueError("元動画を読み込んでから範囲を広げてください")
        if p.phase == "confirmed" and not p.touches(rec.windows[p.origin]):
            raise ValueError("元クリップと重なるプレーを指定してください")
        validate_marks(p, rec.size)
    confirmed = sorted(
        (p for p in edit.points if p.phase == "confirmed"), key=lambda p: p.start or 0
    )
    for left, right in zip(confirmed, confirmed[1:], strict=False):
        if left.end is not None and right.start is not None and left.end >= right.start:
            raise ValueError(
                "確定済みポイントと重なります。既存のポイントを再利用してください"
            )
    here = [p for p in edit.points if p.origin == key or p.touches(window)]
    if edit.check.status == "held" and not edit.check.reason.strip():
        raise ValueError("保留理由を選んでください")
    if edit.check.status == "done" and (
        not here or any(p.phase != "confirmed" for p in here)
    ):
        raise ValueError("すべての境界を確定するか、理由を付けて保留してください")
    # Editing shared boundaries invalidates a prior sign-off on affected neighbours.
    for other, check in doc.checks.items():
        if other == key or check.status != "done":
            continue
        for pid in changed:
            a, b = old.get(pid), points.get(pid)
            if (
                a
                and b
                and a.model_dump(exclude={"marks"}) == b.model_dump(exclude={"marks"})
            ):
                continue
            if any(p and p.touches(rec.windows[other]) for p in (a, b)):
                check.status = "draft"
    for pid in changed:
        doc.boundaries.pop(pid, None)
        if pid in points and points[pid].phase == "confirmed":
            doc.boundaries[pid] = coverage(rec, points[pid])
    doc.points = edit.points
    doc.checks[key] = edit.check
    doc.revision += 1
    return doc


class Conflict(ValueError):
    pass


class Journal:
    def __init__(self, catalog: Catalog, root: Path) -> None:
        self.digest = catalog.store.digest
        self.groups = catalog.groups
        self.root = root / "reviews" / self.digest
        self.root.mkdir(parents=True, exist_ok=True)

    def read(self, e: Entry) -> Document:
        path = self.root / (e.recording + ".json")
        if not path.exists():
            return Document(
                dataset=self.digest,
                recording=e.recording,
                split=e.split,
                source_sha256=e.digest,
            )
        d: Document = Document.model_validate_json(path.read_bytes())
        # An offline draft can predate the archived hash inventory. No confirmed
        # timestamp or manual coordinate may be rebound to a different source.
        if (
            d.source_sha256 is None
            and e.digest is not None
            and not d.boundaries
            and all(p.phase != "confirmed" and not p.marks for p in d.points)
        ):
            d.source_sha256 = e.digest
        if (d.dataset, d.recording, d.split, d.source_sha256) != (
            self.digest,
            e.recording,
            e.split,
            e.digest,
        ):
            raise ValueError("保存時と動画・split・データの版が異なります")
        # Adding a candidate does not change the source clock or the verified
        # annotation ranges. Only recompute the links to this append-only inbox.
        group = self.groups[e.recording]
        keys = {item.key for item in group}
        if not (set(d.checks) | {p.origin for p in d.points}).issubset(keys):
            raise ValueError(
                "保存した候補が一覧にありません。incoming.json の登録を復元してください"
            )
        for span in d.boundaries.values():
            retained = set(span["clips"])
            span["clips"] = [
                item.key
                for item in group
                if item.key in retained
                or (
                    item.new
                    and item.new.start <= span["end"]
                    and span["start"] <= item.new.end
                )
            ]
        return d

    def save(self, e: Entry, edit: Edit, rec: Recording) -> Document:
        with (self.root / (e.recording + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = self.read(e)
            if current.dataset != edit.dataset:
                raise Conflict("データセットの版が変わりました。再読み込みしてください")
            if current.revision != edit.revision:
                raise Conflict(
                    "別のタブで更新されています。再読み込みしてから編集してください"
                )
            if rec.movie:
                rec.movie.check()
            incoming = {p.id: p for p in edit.points}
            # Preserve the last saved revision before removing points or human labels.
            removing = any(
                p.id not in incoming or p.marks.keys() - incoming[p.id].marks.keys()
                for p in current.points
            )
            revision = current.revision
            saved = apply_edit(current, edit, rec, e.key)
            path = self.root / (e.recording + ".json")
            if removing:
                backup = self.root / "history" / e.recording / f"{revision}.json"
                backup.parent.mkdir(parents=True, exist_ok=True)
                if not backup.exists():
                    backup.hardlink_to(path)
                elif not backup.samefile(path):
                    raise Conflict(
                        "同じ版の退避ファイルがあります。保存先を確認してください"
                    )
            save_json_atomic(saved.model_dump(), path)
            return saved

    def overview(self, catalog: Catalog) -> list[dict[str, Any]]:
        docs = {
            name: self.read(entries[0])
            for name, entries in catalog.groups.items()
            if (self.root / (name + ".json")).is_file()
        }
        result = []
        for e in catalog.entries.values():
            d = docs.get(e.recording)
            status = d.checks.get(e.key, Check()).status if d else "unseen"
            pending = (
                sum(
                    len(v["pending"])
                    for v in d.boundaries.values()
                    if e.key in v["clips"]
                )
                if d
                else 0
            )
            result.append(
                dict(
                    key=e.key,
                    title=e.title,
                    recording=e.recording,
                    split=e.split,
                    priority=e.priority,
                    status=status,
                    new=bool(e.new),
                    pending=pending,
                    local=(catalog.sources / (e.recording + ".mp4")).is_file(),
                )
            )
        return result

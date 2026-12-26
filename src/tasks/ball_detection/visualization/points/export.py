"""Portable point archives. Original observations keep their own coordinate and support axes."""

from __future__ import annotations

import json
import tempfile
import zipfile
from collections.abc import Iterator
from typing import Any, BinaryIO

from .catalog import Recording, reusable
from .review import Document, Mark, Point, coverage


def effective_annotation(
    state: str, old: dict[str, Any] | None, mark: Mark | None, rec: Recording
) -> dict[str, Any] | None:
    if state not in {"inherited", "manual"}:
        return None
    assert rec.movie
    if state == "inherited":
        assert old
        row = old["row"]
        balls = [dict(b) for b in row["balls"]]
        presence = row.get("presence") or ("present" if balls else None)
    else:
        assert mark
        present = mark.kind != "no_active_ball"
        presence = "present" if present else "no_active_ball"
        balls = (
            [
                dict(
                    kind=mark.kind,
                    xy_native=[mark.x, mark.y] if mark.x is not None else None,
                )
            ]
            if present
            else []
        )
    for b in balls:
        xy = b["xy_native"]
        b["xy_image"] = (
            [v * w / n for v, w, n in zip(xy, rec.movie.preview, rec.size, strict=True)]
            if xy is not None
            else None
        )
        # Original support indices are in the old clip, not the point.
        support = b.pop("support_frames", None)
        if support is not None and old:
            b["support_original"] = {"clip_id": old["clip_id"], "frames": support}
    return dict(presence=presence, balls=balls)


def frames(rec: Recording, p: Point, doc: Document) -> Iterator[dict[str, Any]]:
    assert rec.movie and p.start is not None and p.end is not None
    span = coverage(rec, p)
    if span != doc.boundaries[p.id]:
        raise ValueError("保存した対応と現在の元動画が一致しません")
    for i, f in enumerate(range(span["first"], span["last"] + 1)):
        live = p.start <= f <= p.end
        previous = rec.originals.get(f)
        old = None
        if previous:
            w, r = previous
            assert w.old
            old = dict(
                clip_id=w.key,
                frame_index=f - w.first,
                image_size=w.old.metadata.image_size,
                row=r.model_dump(mode="json"),
            )
        mark = p.marks.get(str(f))
        if not live:
            state = "context"
        elif mark:
            state = "manual"
        elif previous and reusable(previous[1]):
            state = "inherited"
        else:
            state = "pending"
        yield dict(
            point_id=p.id,
            recording_id=rec.name,
            frame_index=i,
            source_frame_index=f,
            source_pts=rec.movie.pts[f],
            source_time_base=str(rec.time_base),
            split=doc.split,
            is_target=live,
            state=state,
            original=old,
            manual_native=mark.model_dump() if mark else None,
            # "original" always retains the untouched row, even if the human
            # superseded it. Coordinate consumers use the effective label.
            annotation=effective_annotation(state, old, mark, rec),
        )


def archive(rec: Recording, doc: Document, p: Point, *, pending_only: bool) -> BinaryIO:
    if p.phase != "confirmed" or not rec.movie:
        raise ValueError("元動画を照合し、境界を確定してください")
    rec.movie.check()
    out = tempfile.TemporaryFile(mode="w+b")  # noqa: SIM115 - closed by the streaming response
    try:
        with zipfile.ZipFile(out, "w") as z:
            metadata = dict(
                dataset=doc.dataset,
                recording_id=rec.name,
                revision=doc.revision,
                split=doc.split,
                sha256=doc.source_sha256,
                native_size=rec.size,
                image_size=rec.movie.preview,
                point=p.model_dump(exclude={"marks"}),
                span=doc.boundaries[p.id],
                pending_only=pending_only,
            )
            z.writestr("point.json", json.dumps(metadata, ensure_ascii=False, indent=2))
            rows = []
            for row in frames(rec, p, doc):
                if pending_only and row["state"] != "pending":
                    continue
                f = row["source_frame_index"]
                row["image"] = f"frames/{f:09d}.jpg"
                z.writestr(row["image"], rec.movie.jpeg(f))
                rows.append(json.dumps(row, ensure_ascii=False) + "\n")
            z.writestr(
                "frames.jsonl", "".join(rows), compress_type=zipfile.ZIP_DEFLATED
            )
        out.seek(0)
        return out
    except BaseException:
        out.close()
        raise

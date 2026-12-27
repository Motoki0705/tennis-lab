"""The files of the review page: movies, 3D and the lists of clips.

A set is what one reconstruction made of one or more recordings. Its directory holds
``index.json``, ``d/<clip>.json`` and ``v/<clip>.mp4``, and ``v/<clip>-raw.mp4`` without
the drawings. Clips in the index are complete and are kept, so that a stopped run
continues. The site holds the three-camera set at its top and every match of the
standard pipeline in ``match_NNN``. ``index.html`` finds them through ``sets.json``.
A set can carry the values of an earlier set of the same clips next to its own.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import cached_property
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import torch

from ..evaluation.body import Body
from ..features.inputs import Row
from ..visualization.multicamera import render
from .inspection import Clip, document, placed_joints, share, shown_views, summary

PAGE = Path(__file__).parent / "static/inspection.html"
# The three-camera recordings became matches after their set was published. The IDs of
# the clips and the collection of the judgements keep the old names.
THREE_CAMERAS: Row = dict(
    index="index.json",
    reviews="reviews_3cam_3d_v1",
    renamed=dict(video_000="match_004", video_001="match_005", video_002="match_006"),
)


class Reconstructed(Protocol):
    @property
    def names(self) -> list[str]: ...

    @property
    def label(self) -> str: ...

    def read(self, name: str) -> Clip: ...


def compact(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    part.write_text(text)
    part.replace(path)


@dataclass(frozen=True)
class Earlier:
    """A finished set of the same clips. The windows of the new movies must follow the
    same boxes. Then its movies without the drawings are those of the new set too."""

    directory: Path

    @cached_property
    def rows(self) -> dict[str, Row]:
        rows = json.loads((self.directory / "index.json").read_bytes())
        return {r["id"]: r for r in rows}

    @property
    def label(self) -> str:
        (result,) = {str(r["version"]) for r in self.rows.values()}
        return result

    def document(self, name: str) -> Row:
        path = self.directory / self.rows[name]["data"]
        result: Row = json.loads(path.read_bytes())
        return result

    def summary(self, name: str) -> Row:
        """Sets made before ``pose`` was a value of their players have it here too."""
        row, data = dict(self.rows[name]), self.document(name)
        for who in data["joints"]:
            if "pose" not in row[who]:
                pose = None
                if data["body"] is not None:
                    pose = share(np.array([x is not None for x in data["body"][who]]))
                row[who] = dict(row[who], pose=pose)
        return row

    def copy_plain(self, name: str, target: Path) -> None:
        source = self.rows[name]["plain"]
        if source is None:
            raise ValueError(f"{self.directory}: no movie of {name} without drawings")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.directory / source, target)


@dataclass(frozen=True)
class Writer:
    source: Reconstructed
    output: Path
    checkpoints: Path | None  # of the body model, where the clips have bodies
    plain: bool  # also the movie without the drawings
    limit: int  # bytes per movie
    quality: int  # CRF
    earlier: Earlier | None = None

    @cached_property
    def body(self) -> Body | None:
        if self.checkpoints is None:
            return None
        return Body.load(self.checkpoints, torch.device("cpu"))[0]

    def write(self, name: str, drawn: bool) -> Row:
        """``drawn``: the movies of this version are complete and stay as they are."""
        clip = self.source.read(name)
        views = shown_views(clip)
        movie = f"v/{name}.mp4"
        raw = f"v/{name}-raw.mp4" if self.plain else None
        earlier = self.earlier
        if not drawn:
            render(
                name,
                views,
                self.output / movie,
                self.output / raw if raw and earlier is None else None,
                limit=self.limit,
                quality=self.quality,
            )
            if raw and earlier is not None:
                earlier.copy_plain(name, self.output / raw)
        placed = None if self.body is None else placed_joints(clip, self.body)
        data = f"d/{name}.json"
        before = None if earlier is None else earlier.document(name)
        compact(document(clip, placed, before), self.output / data)
        row = summary(clip, views, None if earlier is None else earlier.summary(name))
        return dict(row, video=movie, plain=raw, data=data, version=self.source.label)


_writer: Writer  # of a worker process


def _start(writer: Writer) -> None:
    global _writer
    _writer = writer
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def _write(name: str, drawn: bool) -> tuple[Row, float]:
    start = time.monotonic()
    return _writer.write(name, drawn), time.monotonic() - start


def write_set(
    writer: Writer, names: Sequence[str], *, rewrite: bool, jobs: int
) -> None:
    """``rewrite`` writes the data of complete clips again, but not their movies."""
    index = writer.output / "index.json"
    done: dict[str, Row] = (
        {r["id"]: r for r in json.loads(index.read_bytes())} if index.exists() else {}
    )
    if any(r["version"] != writer.source.label for r in done.values()):
        raise ValueError(f"{writer.output} holds another version")
    drawn = {
        n: n in done and (done[n]["plain"] is not None) == writer.plain for n in names
    }
    pool = ProcessPoolExecutor(jobs, get_context("spawn"), _start, (writer,))
    try:
        waiting = [
            pool.submit(_write, n, drawn[n]) for n in names if rewrite or not drawn[n]
        ]
        for count, future in enumerate(as_completed(waiting), 1):
            row, seconds = future.result()
            done[row["id"]] = row
            compact([done[n] for n in sorted(done)], index)
            files = [
                writer.output / row[k] for k in ("video", "plain", "data") if row[k]
            ]
            size = sum(f.stat().st_size for f in files)
            print(
                f"{count}/{len(waiting)} {row['id']} {row['frames']} frames"
                f" {seconds:.0f} s {size / 1e6:.1f} MB",
                flush=True,
            )
    finally:
        pool.shutdown(cancel_futures=True)


def write_page(site: Path) -> None:
    """The page and the list of the sets found in ``site``."""
    sets: list[Row] = [THREE_CAMERAS] if (site / "index.json").exists() else []
    for path in sorted(site.glob("match_*/index.json")):
        match = path.parent.name
        sets.append(
            dict(
                index=f"{match}/{path.name}",
                reviews=f"reviews_{match}_3d_v1",
                renamed={},
            )
        )
    shown: list[str] = []
    for row in sets:
        clips = json.loads((site / row["index"]).read_bytes())
        shown += {row["renamed"].get(c["rec"], c["rec"]) for c in clips}
    if len(shown) != len(set(shown)):
        raise ValueError(f"{site}: a match in two sets: {sorted(shown)}")
    compact(sets, site / "sets.json")
    shutil.copyfile(PAGE, site / "index.html")

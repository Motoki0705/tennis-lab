"""LATTE-MV rally videos and automatic ball CSVs -> the ``latte_mv`` dataset (pseudo labels).

LATTE-MV's ball positions are the output of the authors' automatic
reconstruction pipeline, not human annotation: every clip records
``label_origin="pseudo"`` and training must decide explicitly how to use them.
``<rally>_ball.csv`` has ``Frame,Visibility,X,Y`` in video pixels for every
decoded frame ``0..N-1`` of a video of the configured ``size``; invisible rows
record ``(0, 0)``. The 2D/3D human
keypoints, paddles, table, metadata and the 3D reconstruction stay beside the
video in the extracted release (``source_video`` names the rally directory).
``root`` holds ``release_data/`` (and its ``unread`` entries), which holds
``match<id>/match<id>_<rally>/`` directories only, and a match without a rally
stops the build. A rally directory holds its
video, its ball CSV and those companions only (macOS ``.DS_Store`` files of the
release are ignored); any other file stops the build. The ball CSV is read as
written: ``\n`` line ends, no empty line, exactly four fields per row, every
number a plain non-negative decimal integer; it is read once and hashed from the
bytes that were parsed.

The release has no split: whole matches go to train, val and test by the
deterministic group split, weighted by frames with a detected ball.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from src.tasks.ball_detection.data.datasets.contracts import (
    LatteMvFrame,
    Size,
    Split,
)
from src.tasks.base.annotation.contracts import Document
from src.utils.data.splits import GroupSplitConfig, make_group_split_map

from .common import (
    Output,
    Release,
    VideoLabels,
    bytes_sha256,
    check_skipped,
    check_tree,
    decimal,
    media_versions,
    probe_all,
    read_release,
    sha256,
    table,
    text_lines,
)

COLUMNS = ("Frame", "Visibility", "X", "Y")
RELEASE_DIR = "release_data"
# Release files beside each rally video that are not read here.
COMPANIONS = (
    "_keypoints_2d.npy",
    "_keypoints_3d.npy",
    "_metadata.json",
    "_paddle.csv",
    "_recon.npy",
    "_table.csv",
)
IGNORED = frozenset({".DS_Store"})
_MATCH = re.compile(r"match(?:0|[1-9][0-9]*)")


class GroupSplit(Document):
    val_ratio: float
    test_ratio: float
    seed: int


class LatteMv(Output):
    dataset: Literal["latte_mv"]
    split: GroupSplit
    # The frame size of the ball CSV positions; every rally video must have it.
    size: Size


def rally_dirs(root: Path) -> list[Path]:
    """``release_data/match<id>/match<id>_<rally>/`` directories, in a stable order."""
    rallies: list[Path] = []
    for match in sorted((root / RELEASE_DIR).iterdir()):
        if not match.is_dir() or not _MATCH.fullmatch(match.name):
            raise ValueError(f"Unexpected entry in the LATTE-MV release: {match}")
        listed = sorted(match.iterdir())
        if not listed:
            # An empty match would vanish and move other matches between splits.
            raise ValueError(f"LATTE-MV match {match.name} has no rally (an incomplete extraction?)")
        for rally in listed:
            if not rally.is_dir() or not re.fullmatch(rf"{match.name}_(?:0|[1-9][0-9]*)", rally.name):
                raise ValueError(f"Unexpected entry in {match}: {rally.name!r}")
            _check_rally(rally)
            rallies.append(rally)
    if not rallies:
        raise FileNotFoundError(f"No LATTE-MV rallies in {root / RELEASE_DIR}")
    return rallies


def _check_rally(rally: Path) -> None:
    """The video and ball CSV, then only the known companions; nothing unconfigured."""
    entries = list(rally.iterdir())
    names = {path.name for path in entries} - IGNORED
    required = {f"{rally.name}.mp4", f"{rally.name}_ball.csv"}
    allowed = required | {rally.name + suffix for suffix in COMPANIONS}
    if any(not path.is_file() for path in entries) or not required <= names <= allowed:
        raise ValueError(
            f"LATTE-MV {rally}: unexpected {sorted(names - allowed)}, absent {sorted(required - names)}"
            " (rally entries must be files)"
        )


def read_ball_csv(data: bytes, path: Path, frame_count: int) -> dict[int, dict[str, Any]]:
    """Fields of every decoded frame; the CSV must list each frame once, in order."""
    rows = table(text_lines(data, str(path), "\n"), ",", COLUMNS, str(path))
    if [decimal(row["Frame"], f"{path} Frame") for row in rows] != list(range(frame_count)):
        raise ValueError(f"{path}: frames must be 0..{frame_count - 1} in order, once each")
    fields: dict[int, dict[str, Any]] = {}
    for row in rows:
        if row["Visibility"] not in ("0", "1"):
            raise ValueError(f"{path}: frame {row['Frame']} has visibility {row['Visibility']!r}")
        where = f"{path} frame {row['Frame']}"
        fields[int(row["Frame"])] = {
            "visibility": int(row["Visibility"]),
            "raw_x": decimal(row["X"], where),
            "raw_y": decimal(row["Y"], where),
        }
    return fields


def latte_mv_videos(config: LatteMv, root: Path) -> Release:
    """Every rally with a detected ball; the release has nothing to exclude."""
    # Every rally is read whole, so no unread entry may lie inside release_data/.
    check_skipped(root, check_tree(root, (RELEASE_DIR,), config.unread), frozenset())
    rallies = rally_dirs(root)
    paths = [rally / f"{rally.name}.mp4" for rally in rallies]
    versions = media_versions(paths)
    timelines = probe_all(paths, config.workers)
    resized = [path.name for path in paths if (timelines[path].width, timelines[path].height) != tuple(config.size)]
    if resized:
        raise ValueError(f"LATTE-MV videos not of the annotated size {config.size}: {resized[:5]} ({len(resized)})")
    labelled: list[tuple[Path, Path, dict[int, dict[str, Any]], list[int]]] = []
    hashes: dict[Path, str] = {}
    weights: dict[str, int] = {}
    without_ball: list[str] = []
    for rally, path in zip(rallies, paths, strict=True):
        csv_path = rally / f"{rally.name}_ball.csv"
        data = read_release(csv_path)
        fields = read_ball_csv(data, csv_path, len(timelines[path].pts))
        hashes[csv_path] = bytes_sha256(data)
        visible = [frame for frame, row in fields.items() if row["visibility"] == 1]
        if not visible:
            without_ball.append(rally.name)
            continue
        labelled.append((rally, csv_path, fields, visible))
        weights[rally.parent.name] = weights.get(rally.parent.name, 0) + len(visible)
    if without_ball:
        # Reported, not skipped silently: the build fails and names them.
        raise ValueError(f"LATTE-MV rallies without any detected ball: {without_ball[:10]} ({len(without_ball)})")
    with ThreadPoolExecutor(max_workers=config.workers) as pool:
        videos_of = [rally / f"{rally.name}.mp4" for rally, _, _, _ in labelled]
        hashes.update(zip(videos_of, pool.map(sha256, videos_of), strict=True))
    split_config = GroupSplitConfig(config.split.val_ratio, config.split.test_ratio, config.split.seed)
    splits: dict[str, Split] = make_group_split_map(dict(sorted(weights.items())), split_config)
    videos = [
        VideoLabels(
            path=rally / f"{rally.name}.mp4",
            timeline=timelines[rally / f"{rally.name}.mp4"],
            clip_prefix=f"latte_mv/{rally.parent.name}/{rally.name}",
            split=splits[rally.parent.name],
            row_model=LatteMvFrame,
            fields=fields,
            empty={},  # every frame has a CSV row
            header={
                "dataset": "latte_mv",
                "recording_id": rally.parent.name,
                "sport": "table_tennis",
                "label_origin": "pseudo",
                "rally_id": rally.name,
                "source_video": (rally / f"{rally.name}.mp4").relative_to(root).as_posix(),
                "annotation_sha256": hashes[csv_path],
                "media_sha256": hashes[rally / f"{rally.name}.mp4"],
            },
        )
        for rally, csv_path, fields, _ in labelled
    ]
    return Release(videos, {}, versions)

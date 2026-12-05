"""Prepare review sheets and freeze manually assigned real-image condition tags."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from io import BytesIO
from itertools import combinations
from pathlib import Path
from typing import TypeVar

from PIL import Image, ImageDraw

from src.tasks.court_detection.scaling.real_split import canonical_sha256, video_id
from src.utils.data.image_record_store import ImageRecordStore, file_sha256

TAGS = ("normal", "strong_shadow", "backlight", "rain", "fog", "unknown")
FIELDS = ("sample_id", "video_id", "split", "tags", "evidence")
DECISION_FIELDS = ("id", "tags", "evidence")
N_REPRESENTATIVES = 6
ALL_COLUMNS = 5
ALL_ROWS = 7
T = TypeVar("T")


@dataclass(frozen=True)
class Frame:
    sample_id: str
    video: str
    split: str

    @property
    def time(self) -> int:
        return int(self.sample_id.rsplit("_", 1)[1])


def registry_frames(path: Path) -> list[Frame]:
    registry = json.loads(path.read_text(encoding="utf-8"))
    digest = registry.pop("sha256")
    if (
        registry["schema"] != "court_real_video_evaluation_v1"
        or registry["version"] != "real-video-v1"
        or registry["seed"] != 42
        or set(registry["splits"]) != {"val", "test"}
        or canonical_sha256(registry) != digest
    ):
        raise ValueError("Expected the intact real-video-v1 registry with seed 42.")
    frames = [
        Frame(sample, video_id(sample), split)
        for split, ids in registry["splits"].items()
        for sample in ids
    ]
    if len({frame.sample_id for frame in frames}) != len(frames):
        raise ValueError("Duplicate registry sample ID.")
    by_video = group_videos(frames)
    if any(len({frame.split for frame in video}) != 1 for video in by_video.values()):
        raise ValueError("Registry has video leakage.")
    return frames


def group_videos(frames: Sequence[Frame]) -> dict[str, list[Frame]]:
    by_video: dict[str, list[Frame]] = defaultdict(list)
    for frame in frames:
        by_video[frame.video].append(frame)
    return {
        video: sorted(items, key=lambda frame: frame.time)
        for video, items in by_video.items()
    }


def evenly_spaced(times: Sequence[int], count: int) -> list[int]:
    """Select distinct frames near equal temporal intervals, including endpoints."""
    if len(times) <= count:
        return list(range(len(times)))
    indices = [0]
    for slot in range(1, count - 1):
        target = times[0] + (times[-1] - times[0]) * slot / (count - 1)
        latest = len(times) - (count - slot)
        indices.append(
            min(
                range(indices[-1] + 1, latest + 1),
                key=lambda index: abs(times[index] - target),
            )
        )
    return [*indices, len(times) - 1]


def image_rows(registry: Path, root: Path) -> tuple[ImageRecordStore, dict[str, int]]:
    source = json.loads(registry.read_text(encoding="utf-8"))["source_sha256"]
    for name in ("dataset.json", "index.npz"):
        if file_sha256(root / name) != source[name]:
            raise ValueError(f"TCD source hash mismatch for {name}.")
    descriptor = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    if descriptor["schema"] != "tennis_court_detector_store_v1":
        raise ValueError("Expected the published TCD JPEG store.")
    store = ImageRecordStore(root, descriptor["storage"])
    rows = {store.record(i)["id"]: i for i in range(len(store))}
    if len(rows) != len(store):
        raise ValueError("Duplicate sample ID in image store.")
    return store, rows


def chunks(sequence: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(sequence), size):
        yield sequence[start : start + size]


def sheet(
    lines: Sequence[tuple[str, Sequence[tuple[str, bytes]]]],
    output: Path,
    *,
    width: int,
    columns: int,
) -> None:
    height = round(width * 9 / 16)
    row_height = height + 32
    canvas = Image.new(
        "RGB", ((width + 3) * columns, row_height * len(lines)), "#20262c"
    )
    draw = ImageDraw.Draw(canvas)
    for line, (heading, frames) in enumerate(lines):
        top = row_height * line
        draw.text((3, top + 1), heading, fill="white")
        for column, (caption, jpeg) in enumerate(frames):
            left = column * (width + 3)
            with Image.open(BytesIO(jpeg)) as picture:
                picture.thumbnail((width, height), Image.Resampling.LANCZOS)
                canvas.paste(picture, (left, top + 15))
            draw.text((left + 3, top + height + 16), caption, fill="white")
    canvas.save(output, quality=91, subsampling=0)


def make_sheets(args: argparse.Namespace) -> None:
    frames = registry_frames(args.registry)
    store, rows = image_rows(args.registry, args.store)
    args.output.mkdir(parents=True, exist_ok=True)
    groups = group_videos(frames)
    if args.video:
        selected = [
            line for video in args.video for line in chunks(groups[video], ALL_COLUMNS)
        ]
        for page, batch in enumerate(chunks(selected, ALL_ROWS), 1):
            lines = [
                (
                    f"{line[0].video} / {line[0].split} / all frames",
                    [
                        (str(frame.time), store.jpeg(rows[frame.sample_id]))
                        for frame in line
                    ],
                )
                for line in batch
            ]
            sheet(
                lines,
                args.output / f"all-{page:02}.jpg",
                width=250,
                columns=ALL_COLUMNS,
            )
        return
    for split in dict.fromkeys(frame.split for frame in frames):
        lines = []
        videos = [group for group in groups.values() if group[0].split == split]
        for number, group in enumerate(videos, 1):
            times = [frame.time for frame in group]
            sample = [group[i] for i in evenly_spaced(times, N_REPRESENTATIVES)]
            heading = (
                f"{split} {number:03}   {group[0].video}   {len(sample)}/{len(group)}"
            )
            images = [
                (str(frame.time), store.jpeg(rows[frame.sample_id])) for frame in sample
            ]
            lines.append((heading, images))
            if len(lines) == 8 or number == len(videos):
                sheet(
                    lines,
                    args.output / f"{split}-{(number - 1) // 8 + 1:02}.jpg",
                    width=192,
                    columns=N_REPRESENTATIVES,
                )
                lines.clear()


def extract_jpegs(args: argparse.Namespace) -> None:
    frames = {frame.sample_id for frame in registry_frames(args.registry)}
    store, rows = image_rows(args.registry, args.store)
    args.output.mkdir(parents=True, exist_ok=True)
    for sample in args.sample_id:
        if sample not in frames:
            raise ValueError(f"Sample is outside the registry: {sample}")
        (args.output / f"{sample}.jpg").write_bytes(store.jpeg(rows[sample]))


def make_b00_sheet(args: argparse.Namespace) -> None:
    capture = json.loads(args.manifest.read_text(encoding="utf-8"))["scene"][
        "captured_frames"
    ]
    items = capture["items"]
    times = [frame["source_frame_index"] for frame in items]
    pictures: list[tuple[str, bytes]] = []
    for index in evenly_spaced(times, 24):
        item = items[index]
        jpeg = item["extracted_jpeg"]
        path = args.scene / jpeg["path"]
        if file_sha256(path) != jpeg["sha256"]:
            raise ValueError(f"B00 capture JPEG hash mismatch: {path}")
        pictures.append((item["camera_id"], path.read_bytes()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lines = [("B00 / captured JPEGs", batch) for batch in chunks(pictures, 4)]
    sheet(lines, args.output, width=300, columns=4)


def parse_tags(value: str) -> tuple[str, ...]:
    tags = tuple(value.split("|"))
    if (
        not set(tags) <= set(TAGS)
        or len(set(tags)) != len(tags)
        or (len(tags) > 1 and bool({"normal", "unknown"}.intersection(tags)))
    ):
        raise ValueError(f"Invalid tag combination {value!r}.")
    return tags


def csv_rows(path: Path, fields: Sequence[str]) -> Iterator[list[str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != list(fields):
            raise ValueError(f"Expected header {fields} in {path}.")
        for line, row in enumerate(reader, 2):
            if len(row) != len(fields) or any(not value.strip() for value in row):
                raise ValueError(f"Missing or extra values in {path} line {line}.")
            yield row


def assemble(frames: Sequence[Frame], decisions: Sequence[Path], output: Path) -> None:
    reviewed = {}
    for path in decisions:
        for identity, tags, evidence in csv_rows(path, DECISION_FIELDS):
            parse_tags(tags)
            if identity in reviewed:
                raise ValueError(f"Duplicate decision for {identity}.")
            reviewed[identity] = (tags, evidence)
    groups = group_videos(frames)
    unused = reviewed.keys() - groups.keys() - {frame.sample_id for frame in frames}
    if unused:
        raise ValueError(f"Decisions outside the registry: {sorted(unused)}")
    resolved = {}
    for video, members in groups.items():
        present = {frame.sample_id for frame in members if frame.sample_id in reviewed}
        if video in reviewed:
            if present:
                raise ValueError(f"Mixing video and frame decisions for {video}.")
            tags, evidence = reviewed[video]
            if tags == "unknown" and len(members) > N_REPRESENTATIVES:
                raise ValueError(f"Unknown requires all-frame decisions for {video}.")
            mode = (
                "all_frames"
                if len(members) <= N_REPRESENTATIVES
                else "representatives_expanded"
            )
            for frame in members:
                resolved[frame.sample_id] = (tags, f"{mode}: {evidence}")
        else:
            if len(present) != len(members):
                raise ValueError(
                    f"Missing frame decisions for {video} ({len(present)}/{len(members)})."
                )
            for frame in members:
                tags, evidence = reviewed[frame.sample_id]
                resolved[frame.sample_id] = (tags, f"all_frames: {evidence}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for frame in frames:
            writer.writerow(
                (frame.sample_id, frame.video, frame.split, *resolved[frame.sample_id])
            )


def validate(frames: Sequence[Frame], path: Path) -> dict[str, object]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    videos: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    overlaps: dict[str, Counter[str]] = defaultdict(Counter)
    overlap_videos: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for position, (frame, row) in enumerate(
        zip(frames, csv_rows(path, FIELDS), strict=True), 1
    ):
        sample, video, split, value, _ = row
        if (sample, video, split) != (frame.sample_id, frame.video, frame.split):
            raise ValueError(
                f"Registry identity or order differs at row {position}: {sample}"
            )
        tags = parse_tags(value)
        for key in ("total", *tags):
            counts[split][key] += 1
            videos[split][key].add(video)
        if len(tags) > 1:
            counts[split]["multi_tag"] += 1
            videos[split]["multi_tag"].add(video)
        for pair in combinations((tag for tag in TAGS if tag in tags), 2):
            key = "|".join(pair)
            overlaps[split][key] += 1
            overlap_videos[split][key].add(video)
    return {
        split: {
            "counts": {
                tag: {"images": counts[split][tag], "videos": len(videos[split][tag])}
                for tag in ("total", *TAGS, "multi_tag")
            },
            "pairwise_overlap": {
                pair: {
                    "images": overlaps[split][pair],
                    "videos": len(overlap_videos[split][pair]),
                }
                for pair in sorted(overlaps[split])
            },
        }
        for split in counts
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("sheets", "extract", "assemble", "validate"):
        command = modes.add_parser(mode)
        command.add_argument("--registry", type=Path, required=True)
        if mode in {"sheets", "extract"}:
            command.add_argument("--store", type=Path, required=True)
            command.add_argument("--output", type=Path, required=True)
        if mode == "sheets":
            command.add_argument(
                "--video",
                action="append",
                help="Render this video's full sequence. Repeat for multiple videos.",
            )
        if mode == "extract":
            command.add_argument("--sample-id", action="append", required=True)
        if mode in {"assemble", "validate"}:
            command.add_argument("--csv", type=Path, required=True)
        if mode == "assemble":
            command.add_argument("--decisions", type=Path, nargs="+", required=True)
    b00 = modes.add_parser("b00")
    b00.add_argument("--manifest", type=Path, required=True)
    b00.add_argument("--scene", type=Path, required=True)
    b00.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "sheets":
        make_sheets(args)
    elif args.mode == "extract":
        extract_jpegs(args)
    elif args.mode == "b00":
        make_b00_sheet(args)
    else:
        frames = registry_frames(args.registry)
        if args.mode == "assemble":
            assemble(frames, args.decisions, args.csv)
        print(json.dumps(validate(frames, args.csv), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

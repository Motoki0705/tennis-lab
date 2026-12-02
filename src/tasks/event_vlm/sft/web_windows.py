"""Materialize short windows from the audited Web JPEGs and preparation PTS."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, get_args

import av

from src.tasks.annotation.migration.legacy_format.contracts import ClipManifest
from src.tasks.ball_refiner_3d.post_training.dataset import sha256_file, verify_file
from src.tasks.base.annotation.jpeg_media import decode_jpeg
from src.tasks.event_vlm.inputs import (
    DEFAULT_AFTER_S,
    DEFAULT_BEFORE_S,
    presentation_span,
)
from src.tasks.event_vlm.media import ENCODER, materialize_presentation_frames
from src.tasks.event_vlm.schema import (
    Asset,
    Candidate,
    PresentationClock,
    Split,
    Window,
)
from src.tasks.event_vlm.sources import (
    SourceView,
    from_web_annotation,
    published_web_partition,
    within,
)
from src.tasks.event_vlm.web_events.campaign import verified_evidence
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic, write_jsonl

from . import INPUT_PINS, WEB_VERSION

WEB_WINDOWS_SCHEMA = "event_vlm.web_windows.v1"


def checked_json(root: Path, ref: dict[str, Any]) -> dict[str, Any]:
    asset = Asset.model_validate(ref)
    value: dict[str, Any] = read_pinned_json(within(root, asset.path), asset.sha256)
    return value


@dataclass(frozen=True)
class WebArchive:
    dataset: Path
    campaign: Path
    prepared: Path
    evidence_cache: Path
    inventory: dict[str, dict[str, Any]]
    results: dict[str, Asset]

    @classmethod
    def load(
        cls, dataset: Path, campaign: Path, prepared: Path, evidence_cache: Path
    ) -> WebArchive:
        digest = INPUT_PINS[WEB_VERSION]
        manifest = read_pinned_json(within(dataset, "manifest.json"), digest)
        inventory = checked_json(campaign, manifest["campaign"]["inventory.json"])
        report = checked_json(dataset, manifest["report"])
        rows = {row["clip_id"]: row for row in inventory["clips"]}
        results = {}
        for item in report["results"]:
            asset = Asset.model_validate(item)
            path = Path(asset.path)
            clip = path.parent.name
            if asset.path != f"clips/{clip}/result.json" or clip in results:
                raise ValueError(f"Unexpected Web result reference: {asset.path}")
            results[clip] = asset
        if (
            len(rows) != manifest["target_clips"]
            or len(results) != manifest["completed_clips"]
        ):
            raise ValueError("Web campaign archive disagrees with the pinned release")
        return cls(dataset, campaign, prepared, evidence_cache, rows, results)

    def evidence(self, result: dict[str, Any], clip_id: str) -> Path:
        asset = Asset.model_validate(result["evidence"])
        path: Path = within(self.campaign, asset.path)
        if path.name == "evidence-location.json":
            location = read_pinned_json(path, asset.sha256)
            if Path(location["path"]).parts[-2:] != (clip_id, "receipt.json"):
                raise ValueError(f"Archived receipt has the wrong clip: {clip_id}")
            path = within(self.evidence_cache, f"{clip_id}/receipt.json")
            verify_file(path, location["sha256"])
        elif asset.path == f"clips/{clip_id}/evidence/receipt.json":
            verify_file(path, asset.sha256)
        else:
            raise ValueError(f"Unexpected evidence receipt for {clip_id}")
        return path


@dataclass(frozen=True)
class WebWindows:
    candidates: tuple[Candidate, ...]
    windows: tuple[Window, ...]
    provenance: dict[str, Any]


def cut_web_clip(
    archive: WebArchive, output: Path, split: Split, row: dict[str, Any]
) -> WebWindows:
    clip_id = row["clip_id"]
    inventory = archive.inventory[clip_id]
    result = checked_json(
        archive.campaign, archive.results[clip_id].model_dump(mode="json")
    )
    prepared_asset = Asset(
        path=inventory["prepared_manifest"],
        sha256=inventory["prepared_manifest_sha256"],
    )
    manifest = ClipManifest.model_validate(
        checked_json(archive.prepared, prepared_asset.model_dump(mode="json"))
    )
    source = manifest.source
    if (
        inventory["media_kind"] != "ball_store_jpeg"
        or any(
            (item["clip_id"], item["split"], item["youtube_id"])
            != (clip_id, split, source.youtube_id)
            for item in (row, result, inventory)
        )
        or source.url != inventory["source_url"]
        or source.sha256 != inventory["source_video_sha256"]
        or manifest.sha256 != inventory["prepared_clip_sha256"]
        or result["labels"]
        != {
            "path": row["labels"]["path"],
            "sha256": row["labels"]["sha256"],
        }
    ):
        raise ValueError(f"Web label or media provenance disagrees: {clip_id}")

    clock = PresentationClock(
        time_base=Fraction(manifest.time_base).as_integer_ratio(),
        frame_pts=tuple(frame.clip_pts for frame in manifest.frames),
        last_duration=manifest.frames[-1].duration_pts,
    )
    fps = Fraction(manifest.nominal_fps).as_integer_ratio()
    size = (1280, 720)
    view = SourceView(
        "cam0",
        Asset(
            path=(Path(prepared_asset.path).parent / manifest.filename).as_posix(),
            sha256=manifest.sha256,
        ),
        clock,
        size,
    )
    candidates = from_web_annotation(
        archive.dataset,
        manifest_sha256=INPUT_PINS[WEB_VERSION],
        clip_id=clip_id,
        split=split,
        fps=fps,
        frames=len(clock.frame_pts),
        camera_views=(view,),
    )
    receipt = archive.evidence(result, clip_id)
    evidence = verified_evidence(receipt.parent)
    if (evidence.width, evidence.height) != size or (
        inventory["media_width"],
        inventory["media_height"],
    ) != size:
        raise ValueError(
            f"Web JPEG dimensions differ from the fixed 720p input: {clip_id}"
        )
    frames = evidence.path / "frames"
    if {path.name for path in frames.iterdir()} != {
        f"{i:05d}.jpg" for i in range(len(clock.frame_pts))
    }:
        raise ValueError(
            f"Web JPEG sequence differs from the preparation ledger: {clip_id}"
        )

    def read_frame(index: int) -> av.VideoFrame:
        data = (frames / f"{index:05d}.jpg").read_bytes()
        return av.VideoFrame.from_ndarray(decode_jpeg(data, *size), format="bgr24")

    spans = [
        presentation_span(clock, c.original_frame, DEFAULT_BEFORE_S, DEFAULT_AFTER_S)
        for c in candidates
    ]
    views = (
        materialize_presentation_frames(output, clip_id, view, fps, spans, read_frame)
        if spans
        else {}
    )
    windows = tuple(
        Window(
            candidate_id=c.candidate_id,
            clip_id=c.clip_id,
            split=split,
            original_fps=fps,
            clip_frames=len(clock.frame_pts),
            source_start=span[0],
            source_stop=span[1],
            target_frame=c.original_frame,
            camera_views=(views[span],),
        )
        for c, span in zip(candidates, spans, strict=True)
    )
    for window, candidate in zip(windows, candidates, strict=True):
        window.require_candidate(candidate)
    return WebWindows(
        candidates,
        windows,
        {
            "split": split,
            "youtube_id": source.youtube_id,
            "source_url": source.url,
            "source_sha256": source.sha256,
            "channel": row["channel"],
            "prepared_clip_sha256": manifest.sha256,
            "prepared_manifest": prepared_asset.model_dump(mode="json"),
            "evidence_receipt_sha256": sha256_file(receipt),
            "labels_sha256": row["labels"]["sha256"],
            "variable_pts": len({f.duration_pts for f in manifest.frames}) > 1,
            "excluded_contacts": result["excluded"],
            "unlabelable_intervals": result["unlabelable"],
        },
    )


def build_web_windows(
    archive: WebArchive, output: Path, *, workers: int = 1, clip_id: str | None = None
) -> None:
    if output.exists() or workers < 1:
        raise ValueError("Choose a new output directory and at least one worker")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
        stage = Path(temporary)
        partitions = {}
        for split in get_args(Split):
            _, rows = published_web_partition(
                archive.dataset, INPUT_PINS[WEB_VERSION], split
            )
            if clip_id is not None:
                rows = [row for row in rows if row["clip_id"] == clip_id]
            partition = stage / split
            partition.mkdir()

            results = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                cut = partial(cut_web_clip, archive, partition, split)
                for i, item in enumerate(pool.map(cut, rows), start=1):
                    results.append(item)
                    print(
                        f"{split} {i}/{len(rows)} windows={len(item.windows)}",
                        flush=True,
                    )
            clips = {
                row["clip_id"]: item.provenance
                for row, item in zip(rows, results, strict=True)
            }
            counts[split] = sum(len(item.windows) for item in results)
            files = {}
            for name in ("candidates", "windows"):
                path = write_jsonl(
                    partition / f"{name}.jsonl",
                    (
                        record.model_dump(mode="json")
                        for item in results
                        for record in getattr(item, name)
                    ),
                )
                files[name] = Asset(
                    path=path.relative_to(stage).as_posix(), sha256=sha256_file(path)
                ).model_dump(mode="json")
            partitions[split] = {"clips": clips, **files}
        if clip_id is not None and not sum(counts.values()):
            raise ValueError(f"Requested Web clip has no windows: {clip_id}")
        manifest = stage / "manifest.json"
        write_json_atomic(
            manifest,
            {
                "schema": WEB_WINDOWS_SCHEMA,
                "source_manifest_sha256": INPUT_PINS[WEB_VERSION],
                "window_seconds": [DEFAULT_BEFORE_S, DEFAULT_AFTER_S],
                "encoding": {
                    "preset": ENCODER["preset"],
                    "crf": ENCODER["crf"],
                    "codec": "libx264",
                    "pyav": av.__version__,
                    "libav": av.library_versions,
                },
                "counts": counts,
                "scope": "full" if clip_id is None else "clip",
                "partitions": partitions,
            },
        )
        stage.rename(output)
    print(
        f"{sha256_file(output / 'manifest.json')}  {output / 'manifest.json'}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "campaign", "prepared", "evidence-cache", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--clip-id")
    args = parser.parse_args()
    archive = WebArchive.load(
        args.dataset, args.campaign, args.prepared, args.evidence_cache
    )
    build_web_windows(archive, args.output, workers=args.workers, clip_id=args.clip_id)


if __name__ == "__main__":
    main()

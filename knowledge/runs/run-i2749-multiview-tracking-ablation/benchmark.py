"""Resolve fixed multiview-v5 references and replay the in-clip baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, fields
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter
from typing import Any, TypeVar, cast

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.multiview_pose.schema import FramePoseCandidates
from src.tennis_scene.multiview_tracking.association import Observations
from src.tennis_scene.multiview_tracking.schema import PoseTracks, TrackingConfig
from src.tennis_scene.multiview_tracking.selection import COURT_HALF_X_M, COURT_HALF_Y_M
from src.tennis_scene.multiview_tracking.storage import read_candidate_store
from src.tennis_scene.multiview_tracking.tracking import track_with_diagnostics
from src.tennis_scene.pipeline.components.people.person_detection import (
    PersonDetectionOutput,
)
from src.tennis_scene.pipeline.components.people.person_features import (
    PersonPoseFeaturesOutput,
    require_alignment,
)
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec, restore_type
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.utils.io import json_value

MANIFEST_SHA = "50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7"
CHECKSUMS_SHA = "d9a1d0ce37955b811ee4550d9f4839bd0007ae891faba60a6653df98a8fa6e0b"
DEV = ("clip_007", "clip_013", "clip_018", "clip_029")
TEST = ("clip_044", "clip_049", "clip_056", "clip_061")
DIAGNOSIS = ("clip_014",)

_Output = TypeVar("_Output")


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_sha256(path: Path, expected: str) -> None:
    if file_sha256(path) != expected:
        raise ValueError(f"Checksum mismatch for {path}")


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False, sort_keys=True) + "\n")
    temporary.replace(path)


def read_pinned(
    root: Path, pin: dict[str, Any], source_key: str, output_type: type[_Output]
) -> _Output:
    root = root.resolve()
    desc = read_component_descriptor(root, pin, node=None, source_sha256=source_key)
    if desc["status"] != "complete" or desc["execution_key"] != pin["execution_key"]:
        raise ValueError(f"Incomplete pinned artifact {pin['path']}")
    value = ArtifactCodec(output_type).load(
        desc["payload"], (root / pin["path"]).parent, desc["arrays"]
    )
    if not isinstance(value, output_type):
        raise TypeError(f"Invalid pinned payload for {pin['path']}")
    return value


@dataclass(frozen=True)
class Clip:
    source: ClipSource
    videos: tuple[Path, ...]
    metadata: dict[str, Any]
    pins: dict[str, Any]
    source_key: str
    candidate_store: Path
    observation_store: Path
    track_store: Path

    @property
    def name(self) -> str:
        return str(self.source.clip_id).rsplit("/", 1)[1]

    def candidates(self) -> FramePoseCandidates:
        pin = self.pins["candidates"]
        source, ref, result = read_candidate_store(
            self.candidate_store, expected_artifact_id=pin["artifact_id"]
        )
        if json_value(source) != json_value(self.source) or json_value(ref) != pin:
            raise ValueError(f"{self.name}: candidate lineage differs from the v5 pin")
        return result

    def observations(
        self, candidates: FramePoseCandidates
    ) -> tuple[tuple[PersonDetectionOutput, PersonPoseFeaturesOutput], ...]:
        pairs = []
        for video, offsets in zip(
            self.source.videos, candidates.detection_offsets, strict=True
        ):
            det = self.observation(
                f"person_detection/{video.camera_id}", PersonDetectionOutput
            )
            pose = self.observation(
                f"person_pose_features/{video.camera_id}", PersonPoseFeaturesOutput
            )
            source_rows = require_alignment(video, det, pose)
            if not np.array_equal(offsets, det.frame_offsets) or not np.array_equal(
                source_rows, np.arange(len(source_rows))
            ):
                raise ValueError(
                    f"{self.name}/{video.camera_id}: candidate/detection rows differ"
                )
            pairs.append((det, pose))
        return tuple(pairs)

    def observation(self, key: str, output_type: type[_Output]) -> _Output:
        return read_pinned(
            self.observation_store,
            self.pins["observations"][key],
            self.source_key,
            output_type,
        )

    def archived_tracks(self) -> PoseTracks:
        return read_pinned(
            self.track_store, self.pins["tracking"], self.source_key, PoseTracks
        )

    def fingerprint(self) -> dict[str, Any]:
        return {
            "source_sha256": self.source_key,
            "videos": {video.camera_id: video.sha256 for video in self.source.videos},
            "fps": self.source.fps,
            "frames": self.source.num_frames,
            "source_frame_ranges": source_frame_ranges(self),
            **{
                key: self.pins[key]
                for key in (
                    "candidates",
                    "tracking",
                    "calibration",
                    "alignment",
                    "observations",
                )
            },
        }


@dataclass(frozen=True)
class Inputs:
    bundle: Path
    candidates: Path
    observations: Path
    tracks: Path

    def clips(
        self, *, names: tuple[str, ...] | None = None, verify_media: bool = True
    ) -> list[Clip]:
        require_sha256(self.bundle / "manifest.json", MANIFEST_SHA)
        require_sha256(self.bundle / "SHA256SUMS", CHECKSUMS_SHA)
        records = read_json(self.bundle / "manifest.json")["clips"]
        if len(records) != 69 or len({x["clip_id"] for x in records}) != 69:
            raise ValueError("Expected all 69 fixed v5 clips")
        clips = [
            self._clip(item, verify_media=verify_media)
            for item in records
            if names is None or item["clip_id"].split("/")[1] in names
        ]
        if names is not None and set(names) != {clip.name for clip in clips}:
            raise ValueError("Some requested clips are missing from v5")
        return clips

    def _clip(self, item: dict[str, Any], *, verify_media: bool) -> Clip:
        clip_id = item["clip_id"]
        video_name, clip_name = clip_id.split("/")
        metadata_path = self.bundle / item["clip_json"]["path"]
        require_sha256(metadata_path, item["clip_json"]["sha256"])
        metadata = read_json(metadata_path)
        scene_path = self.bundle / item["scene"]["path"]
        require_sha256(scene_path, item["scene"]["sha256"])
        scene = read_json(scene_path)
        source_key = scene["source_sha256"]
        if (
            source_key != item["scene"]["source_sha256"]
            or document_digest(scene["source"]) != source_key
        ):
            raise ValueError(f"{clip_id}: v5 source identity mismatch")
        ref = scene["artifacts"]["multiview_scene_inputs"]
        desc = read_component_descriptor(
            scene_path.parent.resolve(),
            ref,
            node="multiview_scene_inputs",
            source_sha256=source_key,
        )
        pins = desc["identity"]["pins"]
        source = cast(ClipSource, restore_type(scene["source"], ClipSource))
        if (source.clip_id, source.num_frames, source.fps) != (
            clip_id,
            item["frames"],
            item["fps"],
        ):
            raise ValueError(f"{clip_id}: v5 source timeline mismatch")
        videos = []
        for media, video in zip(item["cameras"], source.videos, strict=True):
            if (
                media["camera_id"],
                media["sha256"],
                media["num_frames"],
                media["fps"],
            ) != (video.camera_id, video.sha256, video.num_frames, video.fps):
                raise ValueError(f"{clip_id}: inconsistent v5 video pin")
            path = self.bundle / media["path"]
            if verify_media:
                require_sha256(path, video.sha256)
            videos.append(path)
        return Clip(
            source,
            tuple(videos),
            metadata,
            pins,
            source_key,
            self.candidates / clip_id,
            self.observations
            / video_name
            / "clips"
            / clip_name
            / "annotations/tennis_scene",
            self.tracks / clip_id,
        )


def source_frame_ranges(clip: Clip) -> dict[str, tuple[int, int]]:
    if clip.metadata["clip_id"] != clip.source.clip_id:
        raise ValueError("Clip metadata disagrees with v5 source")
    ranges = {
        camera["camera_id"]: (
            camera["source_frame_start"],
            camera["source_frame_end"] + 1,
        )
        for camera in clip.metadata["cameras"]
    }
    if tuple(ranges) != clip.source.camera_ids or any(
        end - start != clip.source.num_frames for start, end in ranges.values()
    ):
        raise ValueError(f"{clip.name}: v5 source ranges disagree with the frame axis")
    return ranges


def split_evidence(clips: list[Clip]) -> dict[str, Any]:
    by_name = {clip.name: clip for clip in clips}
    split = {
        name: [by_name[n] for n in names]
        for name, names in (("dev", DEV), ("test", TEST), ("diagnosis", DIAGNOSIS))
    }
    if set(DIAGNOSIS) & set(TEST + DEV):
        raise ValueError("Diagnostic clip leaked into dev/test")
    common = {}
    gaps = {}
    for camera in clips[0].source.camera_ids:
        early = [
            source_frame_ranges(c)[camera] for c in split["dev"] + split["diagnosis"]
        ]
        late = [source_frame_ranges(c)[camera] for c in split["test"]]
        common[camera] = sum(
            max(0, min(b, d) - max(a, c)) for a, b in early for c, d in late
        )
        gaps[camera] = min(c for c, _ in late) - max(b for _, b in early)
    if any(common.values()) or min(gaps.values()) <= 0:
        raise ValueError("Source video ranges fail the chronological split")
    return {
        **{name: [clip.name for clip in group] for name, group in split.items()},
        "shared_source_frames": common,
        "source_frame_gap_between_blocks": gaps,
    }


def occupancy(tracks: PoseTracks) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    frames: NDArray[np.int64] = np.repeat(
        np.arange(len(tracks.frame_offsets) - 1), np.diff(tracks.frame_offsets)
    )
    picked = np.isin(tracks.track_ids, tracks.selection.selected_track_ids)
    accepted = np.bincount(frames[picked], minlength=len(tracks.frame_offsets) - 1)
    measured = np.bincount(frames[picked & tracks.observed], minlength=len(accepted))
    return accepted, measured


def compare_fields(actual: PoseTracks, archived: PoseTracks) -> list[str]:
    differences = []
    for field in fields(PoseTracks):
        a, b = getattr(actual, field.name), getattr(archived, field.name)
        equal = np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
        if not equal:
            differences.append(field.name)
    return differences


def baseline(inputs: Inputs, output: Path, *, diagnostic_only: bool = False) -> None:
    config = TrackingConfig(players_per_side=2)
    start = perf_counter()
    clips = inputs.clips(names=DIAGNOSIS if diagnostic_only else None)
    rows = {}
    input_records = {}
    for clip in clips:
        candidates = clip.candidates()
        raw = clip.observations(candidates)
        input_records[clip.name] = clip.fingerprint()
        archived = clip.archived_tracks()
        start_track = perf_counter()
        tracks, integration = track_with_diagnostics(
            candidates, fps=clip.source.fps, config=config, reassign_overlaps=False
        )
        seconds = perf_counter() - start_track
        differences = compare_fields(tracks, archived)
        # Later solver versions can add new diagnostics while required measured
        # assignments and all masks stay comparable to the pinned artifact.
        if differences:
            raise ValueError(f"{clip.name}: v5 baseline disagrees in {differences}")
        accepted, measured = occupancy(tracks)
        xyz = Observations.from_candidates(candidates)
        in_bounds = (np.abs(xyz.centres[:, 0].astype(np.float32)) <= COURT_HALF_X_M) & (
            np.abs(xyz.centres[:, 1].astype(np.float32)) <= COURT_HALF_Y_M
        )
        side_counts = np.stack(
            [
                np.bincount(
                    xyz.frames[in_bounds & (sgn * xyz.centres[:, 1] > 0)],
                    minlength=len(measured),
                )
                for sgn in (-1, 1)
            ]
        )
        missing = measured < 4
        rows[clip.name] = {
            "frames": len(measured),
            "candidates": len(candidates.scores),
            "source_rows": sum(len(det.confidence) for det, _ in raw),
            "selected_tracks": tracks.selection.selected_track_ids,
            "all_four_measured": int((measured == 4).sum()),
            "all_four_with_interpolation": int((accepted == 4).sum()),
            "missing_frames": np.flatnonzero(missing).tolist(),
            "missing_with_two_candidates_per_side": int(
                (missing & (side_counts >= 2).all(0)).sum()
            ),
            "missing_with_fewer_candidates_on_some_side": int(
                (missing & (side_counts < 2).any(0)).sum()
            ),
            "fragment_joins": sum(len(slot.joins) for slot in integration.slots)
            if integration
            else 0,
            "tracking_wall_seconds": seconds,
            "solver": [] if integration is None else json_value(integration.solver),
            "solver_total_seconds": 0.0
            if integration is None
            else sum(value.total_seconds for value in integration.timing),
            "solver_margin_seconds": 0.0
            if integration is None
            else sum(value.margin_seconds for value in integration.timing),
        }
        print(clip.name, len(measured), int(missing.sum()), flush=True)
    write_json(
        output / "inputs.json",
        {
            "manifest_sha256": MANIFEST_SHA,
            "sha256sums_sha256": CHECKSUMS_SHA,
            "split": None if diagnostic_only else split_evidence(clips),
            "clips": input_records,
        },
    )
    totals = {
        key: sum(row[key] for row in rows.values())
        for key in (
            "frames",
            "candidates",
            "source_rows",
            "all_four_measured",
            "all_four_with_interpolation",
            "missing_with_two_candidates_per_side",
            "missing_with_fewer_candidates_on_some_side",
            "fragment_joins",
            "tracking_wall_seconds",
        )
    }
    record = {
        "config": json_value(config),
        "clips": rows,
        "totals": totals,
        "wall_seconds": perf_counter() - start,
        "max_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
        "matched_v5_archived_tracks": len(rows),
    }
    write_json(output / "baseline.json", record)
    print(json.dumps(totals, indent=2), flush=True)


def input_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--observations", required=True, type=Path)
    parser.add_argument("--tracks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)


def inputs_from_args(args: argparse.Namespace) -> Inputs:
    inputs = Inputs(args.bundle, args.candidates, args.observations, args.tracks)
    output = args.output.resolve()
    for path in (inputs.bundle, inputs.candidates, inputs.observations, inputs.tracks):
        resolved = path.resolve()
        if output.is_relative_to(resolved) or resolved.is_relative_to(output):
            raise ValueError("Outputs must be separate from all pinned inputs")
    return inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    input_options(parser)
    parser.add_argument("--diagnostic-only", action="store_true")
    args = parser.parse_args()
    baseline(inputs_from_args(args), args.output, diagnostic_only=args.diagnostic_only)


if __name__ == "__main__":
    main()

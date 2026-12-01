"""Audit a checksum-pinned Meiji v6 release against the frozen v5 benchmark."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from render_comparison import View, render_clip

from src.tasks.ball_refiner_3d.post_training.labels import Annotations
from src.tennis_scene.analytics.hitter import HitterScene
from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.evaluation.ball3d.loco_reference import (
    MeijiBenchmark,
    load_meiji_benchmark,
)
from src.tennis_scene.evaluation.body_placement.replay import open_placement_clip
from src.tennis_scene.meiji_v6.identity import GroundTruth
from src.tennis_scene.meiji_v6.inputs import (
    V5_MANIFEST_SHA256,
    FileChecks,
    read_published_tracking,
    regular_file,
    sha256_file,
)
from src.tennis_scene.meiji_v6.release import verify_ball_events
from src.tennis_scene.multiview_tracking.schema import PoseTracks
from src.tennis_scene.pipeline.storage.codec import unpack_value
from src.tennis_scene.player_identity.sidecars import (
    PlayerIdentitySidecars,
    load_player_identity_sidecars,
)
from src.tennis_scene.player_identity.tracking_sidecars import tracking_pins
from src.tennis_scene.schema import SceneResult
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

FloatArray = NDArray[np.float64]
PILOT = ("video_000/clip_062", "video_000/clip_013", "video_000/clip_014")


@dataclass(frozen=True)
class Release:
    benchmark: MeijiBenchmark
    document: dict[str, Any]
    identities: PlayerIdentitySidecars
    checks: FileChecks

    @classmethod
    def read(cls, manifest: Path, pin: str, checks: FileChecks) -> Release:
        document = read_pinned_json(manifest, pin)
        benchmark = load_meiji_benchmark(manifest, expected_sha256=pin)
        identities = document["player_identities"]
        registry, links = (
            identities["identity_registry"],
            identities["player_identity_links"],
        )
        sidecars = load_player_identity_sidecars(
            regular_file(benchmark.root, registry["path"]),
            regular_file(benchmark.root, links["path"]),
            registry_sha256=registry["sha256"],
            links_sha256=links["sha256"],
        )
        return cls(benchmark, document, sidecars, checks)

    def pinned_file(self, reference: dict[str, Any]) -> Path:
        path = regular_file(self.benchmark.root, reference["path"])
        self.checks.check(path, reference["sha256"])
        return path

    def read_scene(self, clip: str) -> tuple[Path, SceneResult]:
        row = self.benchmark.clips[clip]
        exports = row["exports"]
        archive = self.pinned_file(exports["scene/scene"])
        if self.pinned_file(exports["scene/metadata"]) != archive.with_suffix(
            ".metadata.json"
        ):
            raise ValueError(f"{clip}: scene and pinned metadata paths disagree")
        scene = load_scene_result(archive)
        if (scene.num_frames, scene.fps) != (row["frames"], row["fps"]):
            raise ValueError(f"{clip}: SceneResult timeline differs from the manifest")
        self.identities.validate_scene(clip, scene)
        return archive, scene

    def read_store(self, clip: str) -> StoreReader:
        ref = self.benchmark.clips[clip]["scene"]
        index = regular_file(self.benchmark.root, ref["path"])
        return StoreReader(index, document=read_pinned_json(index, ref["sha256"]))


def distribution(values: FloatArray) -> dict[str, int | float]:
    if not values.size:
        return {"count": 0}
    if not np.isfinite(values).all():
        raise ValueError("Audit samples must be finite")
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def placement(
    scene: SceneResult, store: StoreReader
) -> tuple[dict[str, Any], FloatArray]:
    assert scene.player_smpl_valid is not None and scene.player_track_ids is not None
    assert (
        scene.player_frame_global_id_index is not None
        and scene.player_valid is not None
    )
    annotation = scene.metadata["player_identities"]
    valid = scene.player_smpl_valid
    node = "body_placement"
    descriptor = store.descriptor(node)
    saved = unpack_value(
        descriptor["payload"]["players"]["mesh_reprojection_px"],
        regular_file(store.root, store.references[node]["path"]).parent,
        descriptor["arrays"],
    )
    if saved.shape != valid.shape or saved.dtype != np.float32:
        raise ValueError(f"Unexpected saved body residual axes: {store.index_path}")
    errors = saved[scene.player_valid]
    measured = np.isfinite(errors) & (errors < np.finfo(np.float32).max)
    return {
        "all_four_frames": int(valid.all(axis=0).sum()) if len(valid) == 4 else 0,
        "by_track": {
            str(track): int(count)
            for track, count in zip(
                scene.player_track_ids, valid.sum(axis=1), strict=True
            )
        },
        "by_identity": {
            name: int(
                np.count_nonzero(valid & (scene.player_frame_global_id_index == slot))
            )
            for slot, name in enumerate(annotation["registry_ids"])
        },
        "unattributed_placed_rows": int(
            np.count_nonzero(valid & (scene.player_frame_global_id_index < 0))
        ),
        "nonfinite_reprojection_rows": int(np.count_nonzero(~measured)),
    }, errors[measured].astype(np.float64)


def paired_differences(
    old: SceneResult, new: SceneResult
) -> tuple[FloatArray, FloatArray]:
    """Pair rows by unique per-frame GT identity in the common court coordinates."""
    first = old.metadata["player_identities"]["registry_ids"]
    second = new.metadata["player_identities"]["registry_ids"]
    assert (
        old.player_frame_global_id_index is not None
        and new.player_frame_global_id_index is not None
    )
    assert old.player_valid is not None and new.player_valid is not None
    assert old.player_heading_valid is not None and new.player_heading_valid is not None
    frames = np.arange(old.num_frames)
    distances, angles = [], []
    for identity in sorted(set(first) & set(second)):
        a = old.player_frame_global_id_index == first.index(identity)
        b = new.player_frame_global_id_index == second.index(identity)
        matched = (a.sum(axis=0) == 1) & (b.sum(axis=0) == 1)
        old_row, new_row = a.argmax(axis=0), b.argmax(axis=0)
        root_mask = (
            matched
            & old.player_valid[old_row, frames]
            & new.player_valid[new_row, frames]
        )
        old_xyz = old.player_position[old_row[root_mask], frames[root_mask]].astype(
            np.float64
        )
        new_xyz = new.player_position[new_row[root_mask], frames[root_mask]].astype(
            np.float64
        )
        distances.append(np.linalg.norm(new_xyz - old_xyz, axis=1))
        yaw_mask = (
            matched
            & old.player_heading_valid[old_row, frames]
            & new.player_heading_valid[new_row, frames]
        )
        old_yaw = old.player_yaw[old_row[yaw_mask], frames[yaw_mask]].astype(np.float64)
        new_yaw = new.player_yaw[new_row[yaw_mask], frames[yaw_mask]].astype(np.float64)
        delta = new_yaw - old_yaw
        angles.append(np.rad2deg(np.abs(np.arctan2(np.sin(delta), np.cos(delta)))))
    if not distances:
        return np.empty(0), np.empty(0)
    return np.concatenate(distances), np.concatenate(angles)


@dataclass(frozen=True)
class ClipAudit:
    split: str
    frames: int
    events: int
    ball_arrays: int
    placement: dict[str, dict[str, Any]]
    samples: dict[str, FloatArray]
    track: tuple[str, str, str]


def audit_clip(v5: Release, v6: Release, clip: str) -> ClipAudit:
    old_archive, old = v5.read_scene(clip)
    new_archive, new = v6.read_scene(clip)
    if (old.num_frames, old.fps, old.width, old.height) != (
        new.num_frames,
        new.fps,
        new.width,
        new.height,
    ):
        raise ValueError(f"{clip}: v5 and v6 source axes differ")
    a, b = Annotations.from_scene(old), Annotations.from_scene(new)
    if (
        a.events != b.events
        or a.unknown_frames != b.unknown_frames
        or not np.array_equal(a.coverage, b.coverage)
    ):
        raise ValueError(f"{clip}: downstream annotations differ from v5")
    with np.load(new_archive, allow_pickle=False) as archive:
        hitter = HitterScene.from_archive(archive)
        if len(hitter.ball) != new.num_frames or not np.array_equal(
            hitter.players.track_ids, new.player_track_ids
        ):
            raise ValueError(f"{clip}: HitterScene track/timeline mismatch")
    old_store, new_store = v5.read_store(clip), v6.read_store(clip)
    before = old_store.descriptor("event_detection")["payload"]["event_evidence"]
    after = new_store.descriptor("event_detection")["payload"]["event_evidence"]
    parity = verify_ball_events(clip, old_archive, new_archive, before, after)
    row = v6.benchmark.clips[clip]
    if row["ball"]["npy_sha256"] != parity["ball_npy_sha256"]:
        raise ValueError(f"{clip}: manifest ball SHA-256 differs from the archive")
    track = read_published_tracking(v6.benchmark.root, row, v6.checks)
    selected = track.load(PoseTracks).selection.selected_track_ids
    if new.player_track_ids is None or set(selected) != set(
        new.player_track_ids.tolist()
    ):
        raise ValueError(f"{clip}: published tracking and scene select different IDs")
    p5, errors5 = placement(old, old_store)
    p6, errors6 = placement(new, new_store)
    position, heading = paired_differences(old, new)
    return ClipAudit(
        v6.benchmark.splits[clip],
        new.num_frames,
        parity["events"],
        len(parity["ball_npy_sha256"]),
        {"v5": p5, "v6": p6},
        {
            "reprojection_v5_px": errors5,
            "reprojection_v6_px": errors6,
            "position_delta_m": position,
            "yaw_delta_deg": heading,
        },
        (clip, track.reference["artifact_id"], track.reference["sha256"]),
    )


def report(clips: list[ClipAudit]) -> dict[str, Any]:
    frames = sum(clip.frames for clip in clips)
    versions: dict[str, Any] = {}
    for version in ("v5", "v6"):
        counts: Counter[str] = Counter()
        for clip in clips:
            counts.update(clip.placement[version]["by_identity"])
        placement_frames = sum(
            clip.placement[version]["all_four_frames"] for clip in clips
        )
        versions[version] = {
            "all_four_frames": placement_frames,
            "all_four_rate": placement_frames / frames,
            "by_identity": dict(counts),
            **{
                name: sum(clip.placement[version][name] for clip in clips)
                for name in ("unattributed_placed_rows", "nonfinite_reprojection_rows")
            },
        }
        if len(clips) == 1:
            versions[version]["by_track"] = clips[0].placement[version]["by_track"]
    return {
        "clips": len(clips),
        "frames": frames,
        "events": sum(clip.events for clip in clips),
        "ball_arrays": sum(clip.ball_arrays for clip in clips),
        "placement": versions,
        "all_four_rate_delta": versions["v6"]["all_four_rate"]
        - versions["v5"]["all_four_rate"],
        **{
            name: distribution(np.concatenate([clip.samples[name] for clip in clips]))
            for name in clips[0].samples
        },
    }


def render_selected(
    output: Path, v5: Release, v6: Release, chosen: list[str], step: int
) -> dict[str, dict[str, Any]]:
    results = {}
    for clip in chosen:
        views = []
        for version, release in (("v5", v5), ("v6", v6)):
            _, scene = release.read_scene(clip)
            ref = release.benchmark.clips[clip]["scene"]
            body = open_placement_clip(
                regular_file(release.benchmark.root, ref["path"]),
                scene_sha256=ref["sha256"],
            )
            views.append(View(version, scene, body.cameras))
        records = v6.benchmark.clips[clip]["cameras"]
        old_records = v5.benchmark.clips[clip]["cameras"]
        cameras = tuple(item["camera_id"] for item in records)
        if (
            len(cameras) != 4
            or old_records != records
            or any(
                tuple(camera.camera_id for camera in view.cameras) != cameras
                for view in views
            )
        ):
            raise ValueError(
                f"{clip}: two releases do not share the same four camera frames"
            )
        movies = tuple(v6.pinned_file(item) for item in records)
        path = output / "comparison" / f"{clip.split('/')[-1]}_v5-v6.mp4"
        if path.resolve() != path:
            raise ValueError(
                f"Comparison video path must stay in the audit output: {path}"
            )
        rendered = render_clip(path, movies, (views[0], views[1]), step)
        results[clip] = {
            "path": path.relative_to(output).as_posix(),
            "sha256": sha256_file(path),
            "frames": rendered,
            "frame_step": step,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v5-manifest", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frame-step", type=int, default=3)
    args = parser.parse_args()
    if args.frame_step < 1:
        parser.error("--frame-step must be positive")
    output = args.output.resolve()
    manifests = (args.v5_manifest.resolve(), args.manifest.resolve())
    if any(
        output.is_relative_to(path.parent) or path.parent.is_relative_to(output)
        for path in manifests
    ):
        parser.error("Use an audit output directory separate from both frozen releases")
    checks = FileChecks()
    v5 = Release.read(manifests[0], V5_MANIFEST_SHA256, checks)
    v6 = Release.read(manifests[1], args.manifest_sha256, checks)
    if (
        v5.document["benchmark_id"] != "meiji_4cam/multiview-v5"
        or v6.document["benchmark_id"] != "meiji_4cam/multiview-v6"
        or len(v6.benchmark.clips) != 69
        or v5.benchmark.splits != v6.benchmark.splits
    ):
        raise ValueError(
            "Audit requires the v5 and full v6 releases with the same splits"
        )
    annotation = v6.document["player_identities"]["tracking_annotation"]
    truth = GroundTruth.read(
        v6.pinned_file(annotation),
        annotation["sha256"],
        visual_review_sha256=annotation["visual_review_sha256"],
    )
    if v6.identities.links["annotation_sha256"] != truth.sha256:
        raise ValueError("The release links do not pin its reviewed GT")
    clips = {clip: audit_clip(v5, v6, clip) for clip in sorted(v6.benchmark.clips)}
    truth.verify_tracking(tracking_pins(clip.track for clip in clips.values()))
    by_clip = {
        key: {"split": value.split, **report([value])} for key, value in clips.items()
    }
    largest = max(
        by_clip, key=lambda key: by_clip[key]["position_delta_m"].get("p95", -1)
    )
    chosen = list(dict.fromkeys((*PILOT, largest)))
    comparisons = render_selected(output, v5, v6, chosen, args.frame_step)
    write_json_atomic(
        output / "quality-audit.json",
        {
            "manifest_sha256": {"v5": v5.benchmark.sha256, "v6": v6.benchmark.sha256},
            "readback": {
                name: len(clips)
                for name in (
                    "load_scene_result",
                    "MeijiBenchmark",
                    "Annotations.from_scene",
                    "load_player_identity_sidecars",
                    "HitterScene",
                )
            },
            "all": report(list(clips.values())),
            "splits": {
                split: report(
                    [value for value in clips.values() if value.split == split]
                )
                for split in ("train", "val", "test")
            },
            "clips": by_clip,
            "largest_position_p95_clip": largest,
            "comparisons": comparisons,
        },
    )
    print(
        f"Audited {len(clips)} clips and wrote {len(comparisons)} comparison videos",
        flush=True,
    )


if __name__ == "__main__":
    main()

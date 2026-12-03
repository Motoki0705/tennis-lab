"""Audit a checksum-pinned Meiji v6 release against the frozen v5 benchmark."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from runpy import run_path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from render_comparison import View, body_heading, render_clip

from src.tasks.ball_refiner_3d.post_training.labels import Annotations
from src.tennis_scene.analytics.hitter import HitterScene
from src.tennis_scene.archive import load_scene_result
from src.tennis_scene.evaluation.ball3d.loco_reference import (
    MeijiBenchmark,
    load_meiji_benchmark,
)
from src.tennis_scene.evaluation.body_placement.heading import heading_difference_rad
from src.tennis_scene.evaluation.body_placement.replay import open_placement_clip
from src.tennis_scene.meiji_v6.identity import (
    GroundTruth,
    validate_match_default,
)
from src.tennis_scene.meiji_v6.inputs import (
    V5_MANIFEST_SHA256,
    FileChecks,
    PinnedArtifact,
    read_published_tracking,
    regular_file,
    sha256_file,
)
from src.tennis_scene.meiji_v6.release import verify_ball_events
from src.tennis_scene.multiview_scene.inputs import INPUT_NODE
from src.tennis_scene.multiview_tracking.schema import NODE as TRACK_NODE
from src.tennis_scene.multiview_tracking.schema import PoseTracks
from src.tennis_scene.pipeline.storage.codec import unpack_value
from src.tennis_scene.player_identity.export import (
    GALLERY_FILE,
    LINKS_FILE,
    REGISTRY_FILE,
)
from src.tennis_scene.player_identity.meiji_tracking_inputs import AUTO_LINK_INPUTS_FILE
from src.tennis_scene.player_identity.sidecars import (
    PlayerIdentitySidecars,
    load_player_identity_sidecars,
)
from src.tennis_scene.player_identity.tracking_evaluation import (
    compare_tracking_sidecars,
)
from src.tennis_scene.player_identity.tracking_sidecars import tracking_pins
from src.tennis_scene.schema import SceneResult
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

FloatArray = NDArray[np.float64]
PILOT = ("video_000/clip_062", "video_000/clip_013", "video_000/clip_014")
RUNS = Path(__file__).resolve().parent.parent
TRACKING_RUN = RUNS / "run-i2749-multiview-tracking-ablation"
ANNOTATION_SUMMARY_SHA256 = (
    "dac36933670d2d2bba31fd80522bc8df2e852aec5cdf9cf31b1d2c7b477223ee"
)
FLIP_DEG = 120
Occupancy = Callable[[PoseTracks], tuple[NDArray[np.int64], NDArray[np.int64]]]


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


def rate(count: int, denominator: int) -> dict[str, int | float | None]:
    return {
        "count": count,
        "denominator": denominator,
        "rate": count / denominator if denominator else None,
    }


def confirmed_2d_frames(
    path: Path, evidence: dict[str, Any], clip: str, candidate_sha: str, frames: int
) -> tuple[int, NDArray[np.int64]]:
    labels = read_pinned_json(path, evidence["ground_truth_sha256"])
    if (
        labels["version"] != 1
        or labels["clip_id"] != clip
        or labels["candidate_sha256"] != candidate_sha
        or len(labels["frames"]) != evidence["frames"]
    ):
        raise ValueError(f"{clip}: reviewed #2749 candidate labels differ from the pin")
    people = set(labels["players"])
    four = []
    previous = -1
    for row in labels["frames"]:
        frame, confirmed = row["frame"], set(row["confirmed_2d_presence"])
        if (
            type(frame) is not int
            or not previous < frame < frames
            or not confirmed <= set(row["present"]) <= people
        ):
            raise ValueError(f"{clip}: invalid reviewed 2D labels at frame {frame}")
        if len(people) == 4 and confirmed == people:
            four.append(frame)
        previous = frame
    if len(four) != evidence["all_four_2d_present"]:
        raise ValueError(f"{clip}: confirmed 2D counts disagree with #2749")
    return len(labels["frames"]), np.asarray(four, dtype=np.int64)


def measured_four(
    tracks: PoseTracks, occupancy: Occupancy, frames: int, confirmed: NDArray[np.int64]
) -> dict[str, dict[str, int | float | None]]:
    _, measured = occupancy(tracks)
    if measured.shape != (frames,):
        raise ValueError("Tracking and SceneResult frame axes differ")
    four = measured == 4
    return {
        "all": rate(int(four.sum()), frames),
        "four_confirmed_in_2d": rate(int(four[confirmed].sum()), len(confirmed)),
    }


def missing_gaps(missing: NDArray[np.bool_]) -> dict[int, int]:
    changes = np.diff(np.pad(missing, (1, 1)).astype(np.int8))
    lengths = np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)
    return dict(sorted(Counter(int(length) for length in lengths).items()))


def body_flips(heading: FloatArray) -> dict[str, int | float | None]:
    consecutive = np.isfinite(heading[:, :-1]) & np.isfinite(heading[:, 1:])
    change = heading_difference_rad(
        heading[:, 1:][consecutive], heading[:, :-1][consecutive]
    )
    return rate(
        int(np.count_nonzero(np.abs(change) > np.deg2rad(FLIP_DEG))),
        int(consecutive.sum()),
    )


def placement(
    scene: SceneResult, store: StoreReader, heading: FloatArray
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
            str(track): {
                "placed_frames": int(mask.sum()),
                "missing_frames": rate(int(np.count_nonzero(~mask)), len(mask)),
                "missing_gap_counts_by_length_frames": missing_gaps(~mask),
            }
            for track, mask in zip(scene.player_track_ids, valid, strict=True)
        },
        "body_flip_proxy": body_flips(heading),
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
        "reprojection_candidate_rows": int(errors.size),
    }, errors[measured].astype(np.float64)


def paired_differences(
    old: SceneResult, new: SceneResult, old_heading: FloatArray, new_heading: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Pair rows by unique per-frame GT identity in the common court coordinates."""
    first = old.metadata["player_identities"]["registry_ids"]
    second = new.metadata["player_identities"]["registry_ids"]
    assert (
        old.player_frame_global_id_index is not None
        and new.player_frame_global_id_index is not None
    )
    assert old.player_valid is not None and new.player_valid is not None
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
        first_heading, second_heading = (
            old_heading[old_row, frames],
            new_heading[new_row, frames],
        )
        available = matched & np.isfinite(first_heading) & np.isfinite(second_heading)
        angles.append(
            np.rad2deg(
                np.abs(
                    heading_difference_rad(
                        second_heading[available], first_heading[available]
                    )
                )
            )
        )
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
    observations: dict[str, dict[str, Any]]
    reviewed_2d_frames: int
    samples: dict[str, FloatArray]
    track: tuple[str, str, str]


@dataclass(frozen=True)
class ObservationInputs:
    v5_tracking: Path
    review_dir: Path
    review_summary: dict[str, Any]
    occupancy: Occupancy


def audit_clip(
    v5: Release, v6: Release, clip: str, inputs: ObservationInputs
) -> ClipAudit:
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
    for version, path, scene in ((v5, old_archive, old), (v6, new_archive, new)):
        pin = version.benchmark.clips[clip]["exports"]["scene/scene"]["sha256"]
        with (
            version.checks.open(path, pin) as stream,
            np.load(stream, allow_pickle=False) as archive,
        ):
            hitter = HitterScene.from_archive(archive)
            if len(hitter.ball) != scene.num_frames or not np.array_equal(
                hitter.players.track_ids, scene.player_track_ids
            ):
                raise ValueError(f"{clip}: HitterScene track/timeline mismatch")
    old_store, new_store = v5.read_store(clip), v6.read_store(clip)
    before = old_store.descriptor("event_detection")["payload"]["event_evidence"]
    after = new_store.descriptor("event_detection")["payload"]["event_evidence"]
    base_pin = v5.benchmark.clips[clip]["exports"]["scene/scene"]["sha256"]
    with v5.checks.open(old_archive, base_pin) as base:
        parity = verify_ball_events(clip, base, new_archive, before, after)
    row = v6.benchmark.clips[clip]
    if row["ball"]["npy_sha256"] != parity["ball_npy_sha256"]:
        raise ValueError(f"{clip}: manifest ball SHA-256 differs from the archive")
    track = read_published_tracking(v6.benchmark.root, row, v6.checks)
    pins = old_store.descriptor(INPUT_NODE)["identity"]["pins"]
    archived = PinnedArtifact.read(
        inputs.v5_tracking / clip,
        pins["tracking"],
        old_store.source_sha256,
        nodes=(TRACK_NODE,),
    )
    observations = {}
    name = clip.split("/")[-1]
    reviewed, confirmed = 0, np.empty(0, dtype=np.int64)
    if name in inputs.review_summary:
        reviewed, confirmed = confirmed_2d_frames(
            regular_file(inputs.review_dir, f"{name}.json"),
            inputs.review_summary[name],
            clip,
            pins["candidates"]["sha256"],
            old.num_frames,
        )
    for version_name, artifact, scene in (("v5", archived, old), ("v6", track, new)):
        tracks = artifact.load(PoseTracks)
        if scene.player_track_ids is None or set(
            tracks.selection.selected_track_ids
        ) != set(scene.player_track_ids.tolist()):
            raise ValueError(
                f"{clip}: {version_name} tracking and scene select different IDs"
            )
        observations[version_name] = measured_four(
            tracks, inputs.occupancy, scene.num_frames, confirmed
        )
    old_heading, new_heading = body_heading(old), body_heading(new)
    p5, errors5 = placement(old, old_store, old_heading)
    p6, errors6 = placement(new, new_store, new_heading)
    position, heading = paired_differences(old, new, old_heading, new_heading)
    return ClipAudit(
        v6.benchmark.splits[clip],
        new.num_frames,
        parity["events"],
        len(parity["ball_npy_sha256"]),
        {"v5": p5, "v6": p6},
        observations,
        reviewed,
        {
            "reprojection_v5_px": errors5,
            "reprojection_v6_px": errors6,
            "position_delta_m": position,
            "physical_heading_delta_deg": heading,
        },
        (clip, track.reference["artifact_id"], track.reference["sha256"]),
    )


def report(clips: list[ClipAudit]) -> dict[str, Any]:
    frames = sum(clip.frames for clip in clips)
    versions: dict[str, Any] = {}
    for version in ("v5", "v6"):
        counts: Counter[str] = Counter()
        placements = [clip.placement[version] for clip in clips]
        tracks = [track for data in placements for track in data["by_track"].values()]
        gaps: Counter[int] = Counter()
        for data in placements:
            counts.update(data["by_identity"])
        for track in tracks:
            gaps.update(track["missing_gap_counts_by_length_frames"])
        placement_frames = sum(data["all_four_frames"] for data in placements)
        dropped = rate(
            sum(track["missing_frames"]["count"] for track in tracks),
            sum(track["missing_frames"]["denominator"] for track in tracks),
        )
        flips = rate(
            sum(data["body_flip_proxy"]["count"] for data in placements),
            sum(data["body_flip_proxy"]["denominator"] for data in placements),
        )
        versions[version] = {
            "all_four_placed": rate(placement_frames, frames),
            "by_identity": dict(counts),
            "missing_frames": dropped,
            "missing_gap_counts_by_length_frames": dict(sorted(gaps.items())),
            "body_flip_proxy": flips,
            **{
                name: sum(data[name] for data in placements)
                for name in (
                    "unattributed_placed_rows",
                    "nonfinite_reprojection_rows",
                    "reprojection_candidate_rows",
                )
            },
        }
        if len(clips) == 1:
            versions[version]["by_track"] = clips[0].placement[version]["by_track"]
    observed = {
        version: {
            scope: rate(
                sum(clip.observations[version][scope]["count"] for clip in clips),
                sum(clip.observations[version][scope]["denominator"] for clip in clips),
            )
            for scope in ("all", "four_confirmed_in_2d")
        }
        for version in ("v5", "v6")
    }
    return {
        "clips": len(clips),
        "frames": frames,
        "events": sum(clip.events for clip in clips),
        "ball_arrays": sum(clip.ball_arrays for clip in clips),
        "ball": {"outliers": "v5 と同一", "continuity": "v5 と同一"},
        "reviewed_2d_frames": sum(clip.reviewed_2d_frames for clip in clips),
        "four_measured": observed,
        "placement": versions,
        "all_four_rate_delta": versions["v6"]["all_four_placed"]["rate"]
        - versions["v5"]["all_four_placed"]["rate"],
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


def identity_report(
    release: Release, manifest_path: Path, truth: GroundTruth, auto_root: Path
) -> dict[str, Any]:
    binding = read_auto_binding(release, auto_root)
    hashes = binding["files"]
    sidecars = load_player_identity_sidecars(
        regular_file(auto_root, REGISTRY_FILE),
        regular_file(auto_root, LINKS_FILE),
        registry_sha256=hashes[REGISTRY_FILE],
        links_sha256=hashes[LINKS_FILE],
    )
    receipt = regular_file(auto_root, AUTO_LINK_INPUTS_FILE)
    if sidecars.links["identity_gallery_sha256"] != hashes[GALLERY_FILE]:
        raise ValueError("Auto gallery differs from the links bound to the release")
    validate_match_default(
        sidecars, receipt, manifest_path, release.benchmark.sha256, truth
    )
    scores = compare_tracking_sidecars(
        truth.path,
        sidecars,
        receipt,
        RUNS / "run-i2746-cross-clip-player-id-ablation",
        annotation_sha256=truth.sha256,
        visual_review_sha256=truth.visual_review_sha256,
    )
    exceptional = {}
    for clip, rows in release.identities.per_clip.items():
        auto = sidecars.per_clip[clip]
        flagged = [
            {"gt": gt, "auto": predicted}
            for gt, predicted in zip(rows, auto, strict=True)
            if gt["status"] != "accepted" or predicted["status"] != "accepted"
        ]
        if flagged:
            exceptional[clip] = flagged
    return {
        **scores,
        "links_sha256": hashes[LINKS_FILE],
        "mixed_or_unresolved_rows": exceptional,
    }


def read_auto_binding(release: Release, root: Path) -> dict[str, Any]:
    binding = json.loads(regular_file(root, "binding.json").read_bytes())
    if (
        binding["manifest_sha256"] != release.benchmark.sha256
        or binding["tracking_sha256"]
        != {
            clip: row["tracking"]["sha256"]
            for clip, row in release.benchmark.clips.items()
        }
        or set(binding["files"])
        != {REGISTRY_FILE, LINKS_FILE, GALLERY_FILE, AUTO_LINK_INPUTS_FILE}
    ):
        raise ValueError(
            "Expected Auto sidecars bound to the audited V6 manifest and tracking"
        )
    for name, digest in binding["files"].items():
        release.checks.check(regular_file(root, name), digest)
    return binding


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v5-manifest", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument(
        "--v5-tracking",
        required=True,
        type=Path,
        help="Archived v4 tracking store pinned by v5",
    )
    parser.add_argument(
        "--confirmed-2d", required=True, type=Path, help="#2749 ground_truth directory"
    )
    parser.add_argument(
        "--auto-sidecars",
        required=True,
        type=Path,
        help="Published, manifest-bound match_default directory",
    )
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
    if output.is_relative_to(
        args.auto_sidecars.resolve()
    ) or args.auto_sidecars.resolve().is_relative_to(output):
        parser.error("Use an audit output directory separate from the Auto sidecars")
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
    identities = identity_report(v6, manifests[1], truth, args.auto_sidecars.resolve())
    review = read_pinned_json(
        TRACKING_RUN / "annotation_summary.json", ANNOTATION_SUMMARY_SHA256
    )
    inputs = ObservationInputs(
        args.v5_tracking.resolve(),
        args.confirmed_2d.resolve(),
        review["clips"],
        run_path(str(TRACKING_RUN / "benchmark.py"))["occupancy"],
    )
    clips = {
        clip: audit_clip(v5, v6, clip, inputs) for clip in sorted(v6.benchmark.clips)
    }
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
            "definitions": {
                "four_measured": {
                    "numerator": "Exactly four selected tracks with observed=true on the same native frame (#2749 occupancy).",
                    "all_denominator": "All native clip frames.",
                    "confirmed_2d_denominator": "Reviewed native frames with all four distinct people in confirmed_2d_presence.",
                    "review_summary_sha256": ANNOTATION_SUMMARY_SHA256,
                },
                "four_placed": "All four rows have player_smpl_valid=true, divided by all native clip frames.",
                "missing": "False player_smpl_valid rows divided by all frames for each local track. Gap lengths include leading and trailing runs.",
                "body_flip_proxy": {
                    "threshold_deg_strictly_greater": FLIP_DEG,
                    "denominator": "Adjacent native frame pairs of a single local track with valid root, mesh, heading, and horizontal renderer front >=0.10 on both frames.",
                    "numerator": "Pairs with a wrapped difference in physical heading greater than the threshold.",
                },
                "paired_variants": "Same frame and unique GT identity in both versions; root valid for distance, physical front valid for angle. Mixed tracks use the reviewed intervals.",
                "reprojection": "Finite, nonsentinel saved torso maximum mesh reprojection distance in px, among rows with valid root.",
                "auto_link": "One maximum-match permutation for accepted links with accepted GT. Pair metrics use cross-clip pairs of accepted GT; unresolved Auto links count as unlinked.",
                "ball": "Byte equality of all five v5 ball NPY members per clip.",
            },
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
            "identity_linkage": identities,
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

"""Build fixed Meiji geometry from pinned court and player-only ancestors."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.tasks.court_side.hypothesis import PlayerCourtSideConfig, SideEvidence
from src.tasks.court_side.video import pool_side_evidence
from src.tennis_scene.ground_truth import ReferenceIdentity
from src.tennis_scene.pipeline.components.court.court_side import PlayerCourtSideInput
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.runtime.errors import ReconstructionUnavailable
from src.tennis_scene.pipeline.storage.codec import restore_type
from src.tennis_scene.pipeline.video_court.diagnostics import (
    DiagnosedVideoCourt,
    DriftReference,
    drift_identity,
    load_video_drift,
)
from src.tennis_scene.pipeline.video_court.store import VideoCourtStore
from src.tennis_scene.pipeline.video_court_side.artifact import (
    SideAssessment,
    require_accepted_courts,
    shared_calibration_digest,
)
from src.tennis_scene.pipeline.video_court_side.inputs import PinnedSideInputs
from src.tennis_scene.pipeline.video_court_side.prepare import measure_clip_side
from src.utils.checksum import FileIntegrityError
from src.utils.configuration import (
    BoundaryPathField,
    NonHydraPathBoundary,
    PathDirection,
    PathKind,
    PathResolver,
    PathRole,
    RuntimePathRoots,
)
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.io import json_value
from src.utils.paths import PROJECT_ROOT

from .bundle import _lineage
from .loco import FixedCourtGeometry, _require_sha256
from .loco_reference import MeijiBenchmark, load_meiji_benchmark
from .storage import load_typed, read_json, save_typed

PATH_BOUNDARY = NonHydraPathBoundary(
    name="tennis_scene.ball_loco_geometry",
    fields=(
        BoundaryPathField(
            "benchmark", PathRole.DATA, PathDirection.INPUT, PathKind.FILE,
            must_exist=True,
        ),
        BoundaryPathField(
            "archived_clips", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
            must_exist=True, allow_role_root=True,
        ),
        BoundaryPathField(
            "court_store", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
            must_exist=True, allow_role_root=True,
        ),
        BoundaryPathField(
            "drift_store", PathRole.ARTIFACT, PathDirection.INPUT, PathKind.DIRECTORY,
            must_exist=True, allow_role_root=True,
        ),
        BoundaryPathField(
            "output", PathRole.OUTPUT, PathDirection.OUTPUT, PathKind.DIRECTORY,
            allow_role_root=True,
        ),
    ),
)

SCHEMA = "tennis_lab_ball_loco_geometry.v1"
COURT_PLAYER_STAGES = frozenset(
    (
        "court_calibration",
        "court_detection",
        "person_detection",
        "person_appearance_features",
        "person_pose_features",
        "person_tracking",
        "player_selection",
    )
)
# Same player-side and sampling settings as the pinned Meiji player-only run and pipeline.yaml.
PLAYER_SIDE = PlayerCourtSideConfig(
    match_distance_m=3.0,
    symmetry_distance_m=0.5,
    min_motion_m=0.15,
    bottom_border_px=4.0,
    min_frames=8,
    max_cost=0.7,
    min_support=0.2,
    min_margin=0.05,
)
MAX_SAMPLED_FRAMES = 2048


@dataclass(frozen=True)
class GeometryClip:
    split: str
    geometry: FixedCourtGeometry | None
    failure: str | None
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.split not in ("train", "val", "test") or (
            self.geometry is None
        ) != bool(self.failure):
            raise ValueError(
                "Geometry inventory requires a geometry or an explicit failure for each clip"
            )


@dataclass(frozen=True)
class GeometryInventory:
    benchmark_sha256: str
    court_sha256: str
    drift_sha256: str
    player_side: dict[str, Any]
    clips: Mapping[str, GeometryClip]

    def __post_init__(self) -> None:
        _require_sha256(self.benchmark_sha256, self.court_sha256, self.drift_sha256)
        if Counter(row.split for row in self.clips.values()) != {
            "train": 47,
            "val": 11,
            "test": 11,
        }:
            raise ValueError(
                "Geometry inventory must account for all 69 Meiji clips by split"
            )
        side_digest = document_digest(self.player_side)
        if self.player_side.get("evidence") != "player":
            raise ValueError("LOCO requires a player-only shared side")
        for clip, row in self.clips.items():
            geometry = row.geometry
            if geometry is not None and (
                geometry.identity.clip_id != clip
                or geometry.court_sha256 != self.court_sha256
                or geometry.drift_sha256 != self.drift_sha256
                or geometry.player_side_sha256 != side_digest
            ):
                raise ValueError(
                    "Clip geometry disagrees with the pinned common inputs"
                )

    def summary(self) -> dict[str, Any]:
        failures = {
            clip: row.failure for clip, row in self.clips.items() if row.failure
        }
        return {
            "total": len(self.clips),
            "available": len(self.clips) - len(failures),
            "available_by_split": {
                split: sum(
                    row.split == split and row.geometry is not None
                    for row in self.clips.values()
                )
                for split in ("train", "val", "test")
            },
            "failures": failures,
            "warnings": {
                clip: row.warnings for clip, row in self.clips.items() if row.warnings
            },
        }


def load_geometry_inventory(
    directory: Path, *, expected_sha256: str
) -> GeometryInventory:
    inventory: GeometryInventory = load_typed(
        directory, GeometryInventory, schema=SCHEMA, expected_sha256=expected_sha256
    )
    return inventory


def _player_pin(root: Path) -> PinnedSideInputs:
    root = root.resolve()
    index = read_json(root / "scene.json")
    if index.get("schema") != "tennis_scene_index_v1":
        raise ValueError("Unsupported court/player component index")
    source = restore_type(index["source"], ClipSource)
    nodes = (
        "court_calibration",
        *(f"player_selection/{camera}" for camera in source.camera_ids),
    )
    docs = _lineage(root, index, nodes)
    for node, descriptor in docs.items():
        if node.split("/")[0] not in COURT_PLAYER_STAGES or any(
            port.startswith(("ball_", "event_")) for port in descriptor["dependencies"]
        ):
            raise ValueError(f"Ineligible court/player geometry ancestry: {node}")
    return PinnedSideInputs(
        root,
        source,
        index["source_sha256"],
        {node: index["artifacts"][node] for node in nodes},
        "player",
    )


def build_geometry_inventory(
    benchmark: MeijiBenchmark,
    stores: Mapping[str, Path],
    court: DiagnosedVideoCourt,
) -> GeometryInventory:
    """Pool the fixed video orientation using all admissible player-only clips."""
    if stores.keys() != benchmark.splits.keys():
        raise ValueError(
            "Provide a store path for every declared clip, including failed/missing stores"
        )
    court.verify()
    drift = drift_identity(court)["artifact_digest"]
    receipts: dict[str, Any] = {}
    available: dict[
        str, tuple[tuple[PinholeCamera, ...], ReferenceIdentity, tuple[str, ...]]
    ] = {}
    evidence: dict[str, SideEvidence] = {}
    calibration_digests = {}
    rows = {}
    for clip in sorted(stores):
        split = benchmark.splits[clip]
        try:
            pin = _player_pin(stores[clip])
            source = pin.source
            identity = ReferenceIdentity(
                clip,
                source.camera_ids,
                source.num_frames,
                source.fps,
                source.size,
                {v.camera_id: v.sha256 for v in source.videos},
            )
            if source.clip_id != clip or len(identity.camera_ids) != 4:
                raise ValueError("Wrong source clip or camera count in component store")
            benchmark.check_source(identity)
            court.check_source(source)
            require_accepted_courts(court, (clip,), "warn")
            inputs = pin.assemble()
            if not isinstance(inputs, PlayerCourtSideInput):
                raise ValueError("Only player tracks may determine the shared side")
            if inputs.calibration.calibration.camera_ids != source.camera_ids:
                raise ValueError(
                    "Source clip does not have four valid local calibrations"
                )
            signature = shared_calibration_digest(source, inputs.calibration, court)
            measurement, scored = measure_clip_side(
                inputs, PLAYER_SIDE, MAX_SAMPLED_FRAMES
            )
            diagnostics = inputs.calibration.court.diagnostics or {}
            warnings = tuple(
                f"{camera}:{report['reason']}"
                for camera, report in zip(
                    source.camera_ids, diagnostics["drift"], strict=True
                )
                if report["status"] == "warning"
            )
        except (
            ValueError,
            FileNotFoundError,
            FileIntegrityError,
            KeyError,
            ReconstructionUnavailable,
        ) as error:
            code = (
                error.reason
                if isinstance(error, ReconstructionUnavailable)
                else type(error).__name__
            )
            rows[clip] = GeometryClip(split, None, f"{code}: {error}")
            continue
        # Detach the matrices from the per-clip mmap files before reading the next store.
        cameras = tuple(
            v.camera.half_turned(False) for v in inputs.calibration.calibration.views
        )
        available[clip] = (cameras, identity, warnings)
        receipts[clip] = {
            "input_revision": pin.digest,
            "player_measurement": json_value(measurement),
        }
        evidence[clip] = scored
        calibration_digests[clip] = signature
    side_document = {
        "evidence": "player",
        "court_sha256": court.digest,
        "drift_sha256": drift,
        "thresholds": json_value(PLAYER_SIDE),
        "max_sampled_frames": MAX_SAMPLED_FRAMES,
        "clips": receipts,
    }
    pooled = None
    shared = None
    failure: str | None
    if not available:
        failure = "no_eligible_court_player_inputs"
    elif len(set(calibration_digests.values())) != 1:
        failure = "inconsistent_shared_local_calibration"
    else:
        pooled = pool_side_evidence(evidence)
        shared = SideAssessment.judge(pooled, PLAYER_SIDE)
        failure = f"shared_player_court_side_{shared.reason}" if shared.reason else None
        side_document["shared"], side_document["camera_ids"] = (
            json_value(shared),
            list(pooled.camera_ids),
        )
        side_document["reference_camera"] = pooled.reference_camera
    side_document["failure"] = failure
    side_sha256 = document_digest(side_document)
    for clip, (cameras, identity, warnings) in available.items():
        split = benchmark.splits[clip]
        if failure:
            rows[clip] = GeometryClip(split, None, failure, warnings)
            continue
        assert shared is not None and pooled is not None
        turns = shared.hypotheses[0].view_half_turns
        individual = receipts[clip]["player_measurement"]["standalone"]
        if individual["reason"]:
            warnings = (*warnings, f"clip_player_court_side_{individual['reason']}")
        elif tuple(individual["hypotheses"][0]["view_half_turns"]) != turns:
            rows[clip] = GeometryClip(
                split, None, "shared_player_court_side_conflict", warnings
            )
            continue
        geometry = FixedCourtGeometry(
            identity,
            cameras,
            pooled.reference_camera,
            turns,
            court.digest,
            drift,
            calibration_digests[clip],
            side_sha256,
        )
        rows[clip] = GeometryClip(split, geometry, None, warnings)
    return GeometryInventory(benchmark.sha256, court.digest, drift, side_document, rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("benchmark", "archived-clips", "court-store", "drift-store", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("benchmark-sha256", "court-sha256", "drift-sha256"):
        parser.add_argument(f"--{flag}", required=True)
    args = parser.parse_args(argv)
    benchmark_path = args.benchmark.expanduser().resolve()
    output_argument = args.output.expanduser().absolute()
    roots = RuntimePathRoots(
        project_root=PROJECT_ROOT,
        data_root=benchmark_path.parent,
        checkpoint_root=PROJECT_ROOT,
        artifact_root=PROJECT_ROOT,
        output_root=output_argument.resolve(),
        cache_root=PROJECT_ROOT,
        external_asset_root=PROJECT_ROOT,
    )
    paths = PATH_BOUNDARY.validate(
        {
            "benchmark": benchmark_path,
            "archived_clips": args.archived_clips.expanduser().absolute(),
            "court_store": args.court_store.expanduser().absolute(),
            "drift_store": args.drift_store.expanduser().absolute(),
            "output": output_argument,
        },
        resolver=PathResolver(roots),
        independent_artifact_inputs=True,
    )
    output = paths.declared("output").path
    if output.exists() or output_argument.is_symlink():
        raise FileExistsError(f"LOCO geometry output must be a new directory: {output}")

    benchmark = load_meiji_benchmark(
        paths.declared("benchmark").path, expected_sha256=args.benchmark_sha256
    )
    base = VideoCourtStore(paths.declared("court_store").path).load(args.court_sha256)
    court = load_video_drift(
        base, DriftReference(paths.declared("drift_store").path, args.drift_sha256)
    )
    archived_clips = paths.declared("archived_clips").path
    inventory = build_geometry_inventory(
        benchmark,
        {
            clip: archived_clips / clip.split("/")[-1] / "annotations/tennis_scene"
            for clip in benchmark.splits
        },
        court,
    )
    sha = save_typed(output, inventory, GeometryInventory, schema=SCHEMA)
    print(
        json.dumps(
            {"geometry_inventory_sha256": sha, **inventory.summary()}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()

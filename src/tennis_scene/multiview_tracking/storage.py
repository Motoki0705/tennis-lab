"""Read one immutable input revision and publish its derived tracking artifact."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.multiview_pose import schema as frame_schema
from src.tennis_scene.multiview_tracking.fragments import FragmentIntegration
from src.tennis_scene.multiview_tracking.reprojection_inputs import (
    load_reprojection_views,
)
from src.tennis_scene.multiview_tracking.schema import (
    NODE,
    SCHEMA,
    VERSION,
    PoseTracks,
    TrackingConfig,
)
from src.tennis_scene.multiview_tracking.selection import (
    COURT_HALF_X_M,
    COURT_HALF_Y_M,
    MIN_RESIDENCE_FRACTION,
)
from src.tennis_scene.multiview_tracking.tracking import track_with_diagnostics
from src.tennis_scene.pipeline.contracts import ClipSource
from src.tennis_scene.pipeline.provenance.artifacts import document_digest
from src.tennis_scene.pipeline.provenance.source_identity import source_digests
from src.tennis_scene.pipeline.storage.clip_store import ArtifactRef, ClipStore
from src.tennis_scene.pipeline.storage.codec import ArtifactCodec
from src.tennis_scene.pipeline.storage.scene_index import (
    has_scene_index_schema,
    read_component_descriptor,
)
from src.tennis_scene.pipeline.storage.scene_source import (
    match_for_scene,
    read_scene_source,
    scene_source_document,
)
from src.utils.io import json_value

_Output = TypeVar("_Output", frame_schema.FramePoseCandidates, PoseTracks)


def _read(
    directory: Path,
    node: str,
    schema: str,
    version: int,
    output_type: type[_Output],
    *,
    expected_artifact_id: str | None = None,
) -> tuple[ClipSource, ArtifactRef, _Output]:
    root = directory.resolve()
    index = json.loads((root / "scene.json").read_text())
    if (
        not has_scene_index_schema(index)
        or document_digest(index["source"]) != index["source_sha256"]
    ):
        raise ValueError("Invalid clip store source")
    record = index["artifacts"].get(node)
    if record is None or (record["schema"], record["version"]) != (schema, version):
        raise ValueError(f"Missing {schema} v{version} in {root}")
    ref = ArtifactRef(**record)
    if expected_artifact_id is not None and ref.artifact_id != expected_artifact_id:
        raise ValueError(f"The active {node} differs from the pinned artifact ID")
    descriptor = read_component_descriptor(
        root, record, node=node, source_sha256=index["source_sha256"]
    )
    if (
        descriptor.get("status") != "complete"
        or descriptor.get("execution_key") != ref.execution_key
    ):
        raise ValueError(f"Incomplete or inconsistent artifact: {node}")
    value = ArtifactCodec(output_type).load(
        descriptor["payload"], (root / ref.path).parent, descriptor["arrays"]
    )
    source: ClipSource = read_scene_source(root, index["source"])
    if (
        value.camera_ids != source.camera_ids
        or len(value.frame_offsets) != source.num_frames + 1
    ):
        raise ValueError(f"{node} and its source have different camera/frame axes")
    if isinstance(value, PoseTracks):
        reassignment = descriptor.get("provenance", {}).get("observation_reassignment")
        if reassignment is not None:
            _validate_reassignment(value, reassignment)
    return source, ref, value


def _validate_reassignment(tracks: PoseTracks, receipt: object) -> None:
    if not isinstance(receipt, dict) or receipt.get("version") != 1:
        raise ValueError("Unknown observation reassignment provenance version")
    sections = receipt.get("sections")
    cores = receipt.get("core_sections")
    groups = receipt.get("exclusive_groups")
    if (
        not isinstance(sections, list)
        or not isinstance(cores, list)
        or not isinstance(groups, list)
    ):
        raise ValueError("Incomplete observation reassignment provenance")
    measured = tracks.observed
    sample_frames: NDArray[np.int64] = np.repeat(
        np.arange(len(tracks.frame_offsets) - 1), np.diff(tracks.frame_offsets)
    )[measured]
    to_candidate = np.argsort(tracks.candidate_indices[measured])
    ids = tracks.track_ids[measured][to_candidate]
    frames = sample_frames[to_candidate]
    coverage: NDArray[np.int64] = np.zeros(len(ids), dtype=np.int64)
    selected_ids = set(tracks.selection.selected_track_ids)
    for section_id, record in enumerate(sections):
        if not isinstance(record, dict):
            raise ValueError("Invalid observation reassignment section")
        rows = record.get("candidate_indices")
        if (
            record.get("section") != section_id
            or not isinstance(rows, list)
            or not rows
            or any(type(row) is not int or not 0 <= row < len(ids) for row in rows)
        ):
            raise ValueError("Invalid candidate references in reassignment section")
        track_id = record.get("track_id")
        if (
            (ids[rows] != track_id).any()
            or (np.diff(frames[rows]) <= 0).any()
            or (record.get("first_frame"), record.get("last_frame"))
            != (frames[rows[0]], frames[rows[-1]])
            or record.get("selected_slot_track_id")
            != (track_id if track_id in selected_ids else None)
        ):
            raise ValueError(
                "Reassignment candidate membership disagrees with measured tracks"
            )
        np.add.at(coverage, rows, 1)
    if (coverage != 1).any():
        raise ValueError(
            "Reassignment must record every original candidate exactly once"
        )
    if any(
        type(core) is not int or not 0 <= core < len(sections) for core in cores
    ) or len(set(cores)) != len(cores):
        raise ValueError("Invalid fixed core in observation reassignment")
    for core in cores:
        original = sections[core]["original_tracklet"]
        if sum(item["original_tracklet"] == original for item in sections) != 1:
            raise ValueError("A reassignment core has been split")
    for group in groups:
        if (
            not isinstance(group, list)
            or len(group) < 2
            or any(type(i) is not int or not 0 <= i < len(sections) for i in group)
            or len(set(group)) != len(group)
        ):
            raise ValueError("Invalid group of mutually exclusive observations")
        if sum(sections[i]["selected_slot_track_id"] is not None for i in group) > 1:
            raise ValueError(
                "Mutually exclusive observations were simultaneously selected"
            )


def read_candidate_store(
    directory: Path, *, expected_artifact_id: str | None = None
) -> tuple[ClipSource, ArtifactRef, frame_schema.FramePoseCandidates]:
    return _read(
        directory,
        frame_schema.NODE,
        frame_schema.SCHEMA,
        frame_schema.VERSION,
        frame_schema.FramePoseCandidates,
        expected_artifact_id=expected_artifact_id,
    )


def read_tracks(
    directory: Path, *, expected_artifact_id: str | None = None
) -> PoseTracks:
    _, _, value = _read(
        directory,
        NODE,
        SCHEMA,
        VERSION,
        PoseTracks,
        expected_artifact_id=expected_artifact_id,
    )
    return value


def track_store(
    candidates: Path,
    output: Path,
    config: TrackingConfig,
    *,
    expected_artifact_id: str | None = None,
    observations: Path | None = None,
    in_match: bool = False,
) -> ArtifactRef:
    origin, destination = candidates.resolve(), output.resolve()
    if in_match:
        if origin != destination or observations != destination or match_for_scene(destination) is None:
            raise ValueError("Embedded tracking requires the match's candidates and observations")
    elif origin.is_relative_to(destination) or destination.is_relative_to(origin):
        raise ValueError("Tracking requires a separate output clip store")
    source, ref, frame_poses = read_candidate_store(
        origin, expected_artifact_id=expected_artifact_id
    )
    views = None
    if observations is not None:
        if config.fragment_integration is None:
            raise ValueError("An observations store requires overlap reassignment")
        root = observations.resolve()
        if not in_match and (root.is_relative_to(destination) or destination.is_relative_to(root)):
            raise ValueError(
                "Tracking output and original observations must be separate"
            )
        descriptor = read_component_descriptor(
            origin,
            json_value(ref),
            node=frame_schema.NODE,
            source_sha256=document_digest(scene_source_document(origin, source)),
        )
        views = load_reprojection_views(
            root, source, frame_poses, descriptor["provenance"]
        )
    tracks, integration = track_with_diagnostics(
        frame_poses,
        fps=source.fps,
        config=config,
        views=views,
    )
    return publish_tracks(destination, source, ref, config, tracks, integration, in_match=in_match)


def publish_tracks(
    output: Path,
    source: ClipSource,
    ref: ArtifactRef,
    config: TrackingConfig,
    tracks: PoseTracks,
    integration: FragmentIntegration | None,
    *,
    in_match: bool = False,
) -> ArtifactRef:
    """Publish solved tracks against the same revision read by the experiment."""
    store = ClipStore(output, json_value(source))
    if in_match and store.active(frame_schema.NODE) != ref:
        raise ValueError("Tracking refers to superseded candidates")
    if not in_match and store.references().keys() - {NODE}:
        raise ValueError(
            "Tracking output store already contains another recipe's artifacts"
        )
    # The frame pose producer is an independent clip store, so pin it in provenance.
    provenance = {
        "frame_pose_candidates": json_value(ref),
        "config": json_value(config),
        "selection_region": {
            "half_x_m": COURT_HALF_X_M,
            "half_y_m": COURT_HALF_Y_M,
            "min_residence_fraction": MIN_RESIDENCE_FRACTION,
        },
    }
    if integration is not None:
        diagnostics = json_value(integration)
        del diagnostics[
            "timing"
        ]  # Wall-clock measurements do not identify an artifact.
        provenance["slot_solver"] = diagnostics.pop("solver")
        appearance = diagnostics.pop("appearance")
        if appearance is not None:
            provenance["appearance"] = appearance
        reassignment = diagnostics.pop("reassignment")
        _validate_reassignment(tracks, reassignment)
        provenance["observation_reassignment"] = reassignment
        provenance["fragment_integration"] = diagnostics
    identity = {
        "schema": SCHEMA,
        "version": VERSION,
        "source_sha256": store.source_key,
        "implementation": document_digest(source_digests(Path(__file__).parent)),
        **provenance,
    }
    return store.publish(
        NODE,
        tracks,
        ArtifactCodec(PoseTracks),
        schema=SCHEMA,
        version=VERSION,
        identity=identity,
        dependencies={frame_schema.NODE: ref} if in_match else {},
        provenance=provenance,
    )

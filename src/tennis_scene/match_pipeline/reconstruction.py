"""Compose established scene, tracking and publication stages for a match."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.tennis_scene.camera_clock import ClipClock
from src.tennis_scene.match_layout import MatchLayout
from src.tennis_scene.multiview_pose.inputs import PinnedCourtSide, read_saved_inputs
from src.tennis_scene.multiview_pose.reconstruct import DEFAULT_CONFIG, reconstruct
from src.tennis_scene.multiview_pose.schema import NODE as POSE_NODE
from src.tennis_scene.multiview_pose.storage import publish_candidates
from src.tennis_scene.multiview_scene.configuration import MultiviewSceneConfig
from src.tennis_scene.multiview_scene.inputs import FrozenInputs, read_inputs
from src.tennis_scene.multiview_scene.publication import change_publication
from src.tennis_scene.multiview_scene.recipe import (
    adapter_settings,
    make_clip_execution,
    prepare_store,
)
from src.tennis_scene.multiview_tracking.schema import NODE as TRACKS_NODE
from src.tennis_scene.multiview_tracking.schema import (
    PlayersPerSide,
    TrackingConfig,
    side_players,
)
from src.tennis_scene.multiview_tracking.storage import read_tracks, track_store
from src.tennis_scene.pipeline.components.events.event_detection import (
    EVENT_DETECTION,
    EventDetectionConfig,
)
from src.tennis_scene.pipeline.imports.external_ball_geometry import (
    PinnedBallCourt,
    PreparedBallGeometry,
)
from src.tennis_scene.pipeline.imports.external_ball_update import (
    POSITIONS_NODE,
    TRIANGULATION_NODE,
    update_clip,
)
from src.tennis_scene.pipeline.imports.scene_events import replay_scene_events
from src.tennis_scene.pipeline.orchestration.clip_inputs import PreparedDatasetClip
from src.tennis_scene.pipeline.runtime.batching import BatchConfig
from src.tennis_scene.pipeline.runtime.execution_plan import ExecutionPlan
from src.tennis_scene.pipeline.runtime.runner import PlanExecutor
from src.tennis_scene.player_identity.linking import ClipDescriptors, link_players
from src.tennis_scene.player_identity.linking_config import PlayerIdentityLinkingConfig
from src.tennis_scene.player_identity.remap_tracking import SelectedTrackRows
from src.tennis_scene.player_identity.saved_descriptors import (
    tracked_observation_descriptors,
)
from src.tennis_scene.visualization.review.store import StoreReader
from src.utils.checksum import dual_sha256
from src.utils.io import json_value, write_json_atomic

from .geometry import artifact_files, scene_config_snapshot
from .progress import StageResult

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.tennis_scene.configuration.pipeline import PipelineRuntimeConfig
    from src.tennis_scene.pipeline.contracts import ClipSource

    from .clip_stages import ClipStages

_BALL_FIELDS = (
    "ball_uv",
    "ball_vis",
    "ball_3d",
    "ball_3d_valid",
    "ball_rejection_code",
)
# The SMPL vertices of one player in one frame.
_BODY_VERTEX_BYTES = 6890 * 3 * 4


def longest_first(clips: Sequence[PreparedDatasetClip]) -> list[PreparedDatasetClip]:
    """Order the clips so that the last workers do not wait for one long clip."""
    return sorted(clips, key=lambda clip: -clip.media.source.num_frames)


def candidates_and_tracks(
    clip: PreparedDatasetClip,
    pinned: PinnedBallCourt,
    clock: ClipClock,
    players_per_side: PlayersPerSide,
) -> StageResult:
    root = clip.inputs.scene_dir
    side = PinnedCourtSide(pinned.side, pinned.court)
    inputs = read_saved_inputs(root, side).at_reference_times(clock)
    candidates = reconstruct(inputs.observations, DEFAULT_CONFIG)
    pose = publish_candidates(
        root, root, inputs, candidates, DEFAULT_CONFIG, in_match=True
    )
    tracks = track_store(
        root,
        root,
        TrackingConfig(players_per_side=players_per_side),
        expected_artifact_id=pose.artifact_id,
        observations=root,
        in_match=True,
    )
    return StageResult((*artifact_files(root, pose), *artifact_files(root, tracks)))


def triangulate(
    match: MatchLayout,
    clip: PreparedDatasetClip,
    prepared: PreparedBallGeometry,
    clock: ClipClock,
    code: str,
) -> StageResult:
    bounds, root = clip.inputs, clip.inputs.scene_dir
    output = update_clip(
        clip,
        match.ball_positions_json(bounds.record.clip_name),
        prepared,
        clock,
        code,
    )
    store = StoreReader(root / "scene.json")
    nodes = (POSITIONS_NODE, TRIANGULATION_NODE, "scene_assembly")
    files = tuple(
        path
        for node in nodes
        for path in (root / store.references[node]["path"]).parent.iterdir()
        if path.is_file()
    )
    return StageResult(
        files, {key: output[key] for key in ("valid_3d", "frames", "geometry", "camera_clock")}
    )


def tracked_scene_inputs(
    clip: PreparedDatasetClip,
    store: StoreReader,
    prepared: PreparedBallGeometry,
    positions_sha256: str,
    runtime: MultiviewSceneConfig,
    players_per_side: PlayersPerSide,
) -> tuple[ClipSource, FrozenInputs]:
    prepared.require_index(store.document)
    assembly = store.descriptor("scene_assembly")
    ball = store.descriptor(TRIANGULATION_NODE)
    positions = store.descriptor(POSITIONS_NODE)
    external = assembly["payload"]["metadata"].get("external_ball")
    alignment_ref = json_value(prepared.reference)
    positions_ref = store.references[POSITIONS_NODE]
    if (
        assembly["dependencies"]
        != {
            "calibration": json_value(prepared.calibration),
            "alignment": alignment_ref,
            "ball": store.references[TRIANGULATION_NODE],
        }
        or ball["dependencies"]
        != {"positions": positions_ref, "alignment": alignment_ref}
        or positions["payload"]["sha256"] != positions_sha256
        or not isinstance(external, dict)
        or external["input_sha256"] != positions_sha256
        or external["positions"] != positions_ref
        or external["camera_geometry"] != alignment_ref
        or external["geometry_provenance"] != prepared.provenance
        or assembly["payload"]["metadata"]["court_reference"]
        != prepared.alignment.document
    ):
        raise ValueError(
            "Multiview scene does not use the prepared cameras and annotated ball"
        )
    side = store.descriptor(POSE_NODE)["provenance"]["court_side"]
    for key, prepared_key in (
        ("digest", "shared_side_digest"),
        ("diagnostics_digest", "shared_side_diagnostics_digest"),
        ("court_digest", "shared_court_digest"),
        ("drift_digest", "shared_court_drift_digest"),
        ("calibration_digest", "calibration_digest"),
        ("reference_camera", "reference_camera"),
        ("view_half_turns", "view_half_turns"),
    ):
        if side[key] != prepared.provenance[prepared_key]:
            raise ValueError(
                f"Multiview tracking and prepared camera geometry disagree: {key}"
            )
    source, frozen = read_inputs(
        clip.inputs,
        store,
        store,
        clip.inputs.scene_dir,
        players_per_side=players_per_side,
        threshold=runtime.human_vis_threshold,
        crops=runtime.crops,
    )
    return source, frozen


def scene_working_bytes(
    clips: Sequence[PreparedDatasetClip],
    players_per_side: Mapping[str, PlayersPerSide],
    *,
    long_clips: bool,
) -> int:
    """How many bytes of arrays one CPU process may hold for the scene of a clip.

    ``long_clips`` says that the match has ``--max-sampled-frames``. Its longest clip can
    then need more than the standard limit. Assembling or exporting a scene counts the
    arrays three times: twice to read them, and once for the result. A fourth share is
    for the observations and the metadata, which are far smaller than the vertices.
    """
    standard: int = BatchConfig().max_working_bytes
    if not long_clips:
        return standard
    most_bodies: int = max(
        clip.media.source.num_frames
        * sum(side_players(players_per_side[clip.inputs.record.clip_name]))
        for clip in clips
    )
    return max(standard, 4 * most_bodies * _BODY_VERTEX_BYTES)


def build_tracked_scenes(
    match: MatchLayout,
    clips: Sequence[PreparedDatasetClip],
    runtime: MultiviewSceneConfig,
    workspace: Path,
    geometry: Mapping[str, PreparedBallGeometry],
    code: str,
    players_per_side: Mapping[str, PlayersPerSide],
    max_working_bytes: int,
) -> StageResult:
    executions = []
    expected = {}
    settings = adapter_settings(runtime, code)
    for clip in clips:
        name = clip.inputs.record.clip_name
        source_store = StoreReader(clip.inputs.scene_dir / "scene.json")
        source, frozen = tracked_scene_inputs(
            clip,
            source_store,
            geometry[name],
            dual_sha256(match.ball_positions_json(name)),
            runtime,
            players_per_side[name],
        )
        prepared = prepare_store(
            MatchLayout(workspace / clip.inputs.record.match_id).clip_scene_dir(
                clip.inputs.record.clip_name
            ),
            source,
            frozen,
            source_store.index_path,
            settings,
        )
        expected[source.clip_id] = (prepared, clip)
        executions.append(
            make_clip_execution(prepared, runtime, code, prepare_only=False)
        )

    plan = ExecutionPlan(executions)
    executor = PlanExecutor(
        plan, batching=BatchConfig(max_working_bytes=max_working_bytes)
    )

    def validate(key: str) -> None:
        prepared, clip = expected[key]
        clip.inputs.snapshot.assert_unchanged()
        if dual_sha256(prepared.legacy_index) != prepared.pins["legacy_index_sha256"]:
            raise ValueError(f"{key}: upstream scene changed during reconstruction")
        from src.tennis_scene.multiview_scene.report import scene_fields

        result = executor.output(plan.scene_key(key))
        ball = scene_fields(StoreReader(prepared.legacy_index), _BALL_FIELDS)
        if (
            result.metadata["status"] != "ok"
            or result.metadata["reused_alignment"] != prepared.pins["alignment"]
            or result.metadata["reused_ball"] != prepared.pins["ball"]
            or result.metadata["external_ball"] != prepared.pins["external_ball"]
            or any(
                not np.array_equal(getattr(result, name), value)
                for name, value in ball.items()
            )
        ):
            raise ValueError(
                f"{key}: incomplete multiview scene or changed ball arrays"
            )

    executor.run(before_export=validate)
    return StageResult(
        tuple(
            path
            for spec in executions
            for path in spec.store.root.rglob("*")
            if path.is_file()
            and not path.name.endswith(".lock")
            # A process that was killed leaves its unfinished files behind.
            and not any(part.startswith(".writing-") for part in path.parts)
        )
    )


def adopt_tracked_scene(
    match: MatchLayout, clip: PreparedDatasetClip, workspace: Path
) -> StageResult:
    change_publication(match.root, workspace, [clip.inputs.record], restore=False)
    receipts = clip.inputs.scene_dir / "updates" / "multiview_scene"
    return StageResult(tuple(receipts.glob("*.json")))


def publish_events(
    match: MatchLayout, clip: PreparedDatasetClip, code: str, commit: str
) -> StageResult:
    root = clip.inputs.scene_dir
    _, archive, index = replay_scene_events(
        root,
        EventDetectionConfig("annotation", match_directory=match.root),
        code_commit=commit,
        code_identity=code,
    )
    store = StoreReader(root / "scene.json")
    pins = store.descriptor("multiview_scene_inputs")["identity"]["pins"]
    event = (root / index["artifacts"][EVENT_DETECTION]["path"]).parent
    return StageResult(
        (
            *(path for path in event.iterdir() if path.is_file()),
            archive,
            archive.with_suffix(".metadata.json"),
        ),
        {
            "decision": store.descriptor(POSE_NODE)["provenance"]["court_side"],
            "alignment": pins["alignment"],
        },
    )


def record_court_sides(
    match: MatchLayout,
    clips: Sequence[PreparedDatasetClip],
    court_sides: Mapping[str, dict[str, Any]],
) -> StageResult:
    """List the court side that the published scene of each clip uses."""
    summary = match.shared_scene_dir / "court_side.json"
    records = (clip.inputs.record for clip in clips)
    write_json_atomic(
        summary,
        {
            "schema": "tennis_scene.match_court_side",
            "schema_version": 1,
            "clips": {
                record.clip_id: court_sides[record.clip_name] for record in records
            },
        },
    )
    return StageResult((summary,))


def _identity_evidence(
    clip: PreparedDatasetClip, visibility_threshold: float
) -> tuple[ClipDescriptors, dict[str, Any], str]:
    """Read the appearance of the tracks that the published scene uses."""
    key, root = clip.inputs.record.clip_id, clip.inputs.scene_dir
    store = StoreReader(root / "scene.json")
    track = store.references[TRACKS_NODE]
    tracks = read_tracks(root, expected_artifact_id=track["artifact_id"])
    original = store.descriptor("multiview_scene_inputs")["identity"]["pins"]
    if original["tracking"] != track:
        raise ValueError(
            f"{key}: identity linking would consume different tracks from the scene"
        )
    manifest = json.loads(clip.inputs.manifest_path.read_text())
    appearance, receipt = tracked_observation_descriptors(
        clip.media.source,
        SelectedTrackRows.from_tracks(tracks),
        store,
        original["observations"],
        start_sec=manifest["global_start_sec"],
        tracking_sha256=track["sha256"],
        visibility_threshold=visibility_threshold,
    )
    return appearance, receipt, track["sha256"]


def link_identities(
    match: MatchLayout,
    clips: Sequence[PreparedDatasetClip],
    runtime: PipelineRuntimeConfig,
    code: str,
    clip_stages: ClipStages,
) -> StageResult:
    from src.tennis_scene.pipeline.orchestration.identity_publication import (
        publish_tracked_video,
        recover_video_publication,
    )

    recover_video_publication(
        match.player_identity_store,
        {clip.inputs.record.clip_id: clip.inputs.scene_dir for clip in clips},
    )
    evidence = clip_stages.map(
        "player_identity/evidence",
        _identity_evidence,
        {
            clip.inputs.record.clip_id: (clip, runtime.human_vis_threshold)
            for clip in longest_first(clips)
        },
    )
    config = PlayerIdentityLinkingConfig.preset("match_default")
    linking = link_players(
        [evidence[clip.inputs.record.clip_id][0] for clip in clips],
        config,
        identity_scope=match.match_id,
    )
    files, digests = publish_tracked_video(
        match.player_identity_store,
        longest_first(clips),
        linking,
        config,
        tracking={key: tracking for key, (_, _, tracking) in evidence.items()},
        evidence={key: receipt for key, (_, receipt, _) in evidence.items()},
        code=code,
        pipeline_yaml=scene_config_snapshot(runtime),
        for_each_clip=partial(clip_stages.map, "player_identity/export"),
    )
    return StageResult(files, {"anchor_clip_id": linking.anchor_clip_id}, digests)

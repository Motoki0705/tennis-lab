"""Read frozen clip observations, keeping detailed annotations out of event detection."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import hypot
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.geometry import (
    BallTrajectory,
    FittedRacketContact,
    GeometryEvent,
)
from src.tennis_scene.analytics.hitter import (
    DEFAULT_THRESHOLDS as HITTER_THRESHOLDS,
)
from src.tennis_scene.analytics.hitter import (
    HitterScene,
    estimate_hitter,
    fitted_court_side,
)
from src.tennis_scene.analytics.ingest.annotation import SERVE_SUBTYPES, AnnotatedClip
from src.tennis_scene.analytics.point_outcome.sequence_settings import (
    CONTACT_TIME_GUARD_FRAMES,
)
from src.tennis_scene.analytics.profiles import CourtNetProfile
from src.tennis_scene.ball_events.observations import PlayerEvidence
from src.tennis_scene.ball_events.rules import (
    CONTACT_KIND_UNSUPPORTED,
    DEFAULT_THRESHOLDS,
    BallEvent,
    analyze_ball_events,
)
from src.tennis_scene.camera_clock import ClipClock, ball_camera_clock
from src.tennis_scene.generate_dataset.manifest import ClipManifest
from src.tennis_scene.match_manifest import MatchInventory
from src.tennis_scene.pipeline.storage.codec import unpack_value
from src.tennis_scene.pipeline.storage.scene_index import read_component_descriptor
from src.utils.inference_benchmark_inputs import read_pinned_json

AUTO_SOURCE = "ball_events.analyze_ball_events/v3-rule"
AUTO_NETWARD_MPS = 3.0
AUTO_BASELINE_TOLERANCE_M = 1.75
AUTO_SERVE_MIN_HEIGHT_M = 0.25
AUTO_RETRY_MAX_INCOMING_MPS = 8.0
AUTO_RETRY_UNDERHAND_MAX_M = 0.65
AUTO_RETRY_OVERHEAD_MIN_M = 1.5
UNSUPPORTED_CONTACT = frozenset({"spans_ball_gap", "motion_unobserved", CONTACT_KIND_UNSUPPORTED})

_BALL_COLUMNS = ("ball_3d", "ball_3d_valid")
_PLAYER_COLUMNS = (
    "player_position",
    "player_valid",
    "player_kp_3d",
    "player_kp_3d_vis",
    "player_track_ids",
)


def digest_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


def reconstruction_row(clip: AnnotatedClip) -> dict[str, Any]:
    """Select the scene index, event component and frame grid for an observation."""
    sources = clip.provenance
    index = sources["scene_index"]
    event = sources["event_detection"]
    relative = Path(event["path"]).relative_to(Path(index["path"]).parent)
    return {
        "clip_id": clip.clip_id,
        "frames": clip.clip.num_frames,
        "fps": clip.clip.fps,
        "clip_json": sources["clip_json"],
        "scene": index,
        "ball_events": {
            "component": {**event, "path": relative.as_posix()},
            "annotation_sha256": sources["annotation_provenance"]["annotation_sha256"],
        },
    }


@dataclass(frozen=True, slots=True)
class ObservationClip:
    clip_id: str
    frames: int
    fps: float
    assembly_sha256: str
    arrays: Mapping[str, Any]
    projected_ball_sha256: str | None = None
    ball_direct_support: NDArray[np.bool_] | None = None
    ball_shared_frames: int | None = None

    @property
    def observation_sha256(self) -> str:
        return self.projected_ball_sha256 or self.assembly_sha256

    def trajectory(self, coverage: NDArray[np.bool_]) -> BallTrajectory:
        return BallTrajectory(
            self.arrays["ball_3d"], self.arrays["ball_3d_valid"], self.fps, coverage,
            estimated=self.arrays.get("ball_3d_estimated"),
            shared_frames=self.ball_shared_frames,
        )

    def hitter_scene(self) -> HitterScene:
        arrays = self.arrays
        return HitterScene(
            arrays["ball_3d"],
            arrays["ball_3d_valid"],
            PlayerEvidence.from_pose(*(arrays[name] for name in _PLAYER_COLUMNS)),
            self.fps,
        )


def unlabeled_match_row(inventory: MatchInventory, clip: ClipManifest) -> dict[str, Any]:
    directory, index = inventory.scene_index(clip.clip_id)
    return {
        "clip_id": clip.clip_id,
        "frames": clip.num_frames,
        "fps": clip.fps,
        "scene": {
            **inventory.reference(directory / "scene.json"),
            "source_sha256": index["source_sha256"],
            "revision": index["revision"],
        },
    }


def _read_assembly(
    root: Path, row: dict[str, Any]
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    root = root.resolve(strict=True)
    index_ref = row["scene"]
    index_path = (root / index_ref["path"]).resolve()
    if not index_path.is_relative_to(root):
        raise ValueError("Scene index escapes the release root")
    index = read_pinned_json(index_path, index_ref["sha256"])
    source = index_ref["source_sha256"]
    if index["source"]["clip_id"] != row["clip_id"] or index["source_sha256"] != source:
        raise ValueError(f"{row['clip_id']}: scene component identity mismatch")
    ref = index["artifacts"]["scene_assembly"]
    base = read_component_descriptor(
        index_path.parent, ref, node="scene_assembly", source_sha256=source
    )
    payload = base["payload"]
    if (
        (payload["num_frames"], payload["fps"], payload["metadata"]["dataset_clip_id"])
        != (row["frames"], row["fps"], row["clip_id"])
        or {"ball_events", "player_identities"} & payload["metadata"].keys()
    ):
        raise ValueError(f"{row['clip_id']}: invalid unlabeled scene assembly")
    return index_path.parent, index, base


def _ball_views(
    directory: Path, ref: dict[str, Any], base: dict[str, Any], row: dict[str, Any]
) -> NDArray[np.bool_]:
    """Which views see the ball, each in its own frames."""
    views = np.asarray(
        unpack_value(
            base["payload"]["ball_vis"], (directory / ref["path"]).resolve().parent, base["arrays"]
        )
    )
    if views.dtype != np.bool_ or views.ndim != 2 or views.shape[1] != row["frames"]:
        raise ValueError(f"{row['clip_id']}: invalid per-view ball observations")
    return views


def _decode_observations(
    directory: Path, index: dict[str, Any], base: dict[str, Any],
    row: dict[str, Any], names: tuple[str, ...],
    *, read_ball_support: bool = False,
) -> ObservationClip:
    ref = index["artifacts"]["scene_assembly"]
    payload = base["payload"]
    arrays = unpack_value(
        {name: payload[name] for name in names},
        (directory / ref["path"]).resolve().parent,
        base["arrays"],
    )
    if arrays["ball_3d"].shape != (row["frames"], 3) or arrays["ball_3d"].dtype != np.float32:
        raise ValueError(f"{row['clip_id']}: invalid ball observations")
    direct = None
    if read_ball_support and payload.get("ball_vis") is not None:
        metadata = payload["metadata"]
        external = metadata.get("external_ball")
        has_status_codes = external is not None and "status_codes" in external
        detected_views = (
            external is None
            and "reused_ball" not in metadata
            and metadata.get("ball_observation_contract") == "single_detection_per_camera_frame"
        )
        if has_status_codes or detected_views:
            views = _ball_views(directory, ref, base, row)
            if has_status_codes:
                statuses = np.asarray(external["status_codes"])
                labels = external["status_labels"]
                if (
                    statuses.shape != views.shape
                    or not np.issubdtype(statuses.dtype, np.integer)
                    or "observed" not in labels
                    or ((statuses < 0) | (statuses >= len(labels))).any()
                ):
                    raise ValueError(f"{row['clip_id']}: invalid ball observation status")
                views = views & (statuses == labels.index("observed"))
            direct = views.sum(axis=0) >= 2
    clock = ball_camera_clock(base)
    return ObservationClip(
        row["clip_id"], row["frames"], float(row["fps"]), ref["sha256"], arrays,
        ball_direct_support=direct,
        ball_shared_frames=None if clock is None else ClipClock(clock).shared_frames(
            _ball_views(directory, ref, base, row)
        ),
    )


def read_unlabeled_observations(
    root: Path, row: dict[str, Any], *, extra_columns: tuple[str, ...] = (),
    required_scene_version: int | None = None,
    read_ball_support: bool = False,
) -> ObservationClip:
    """Read selected columns from scene assembly without opening annotation assets."""
    directory, index, base = _read_assembly(root, row)
    if required_scene_version is not None:
        version = base["payload"]["metadata"].get("scene_schema_version")
        if type(version) is not int or version != required_scene_version or base["output_version"] != required_scene_version:
            raise ValueError(f"{row['clip_id']}: scene assembly requires SceneResult v{required_scene_version} metadata and descriptor")
    columns = (*_BALL_COLUMNS, *_PLAYER_COLUMNS, *extra_columns)
    if read_ball_support and "ball_3d_estimated" in base["payload"]:
        columns = (*columns, "ball_3d_estimated")
    return _decode_observations(directory, index, base, row, tuple(dict.fromkeys(columns)), read_ball_support=read_ball_support)


def read_observations(
    root: Path, row: dict[str, Any], *, with_players: bool,
    extra_columns: tuple[str, ...] = (),
) -> ObservationClip:
    """Verify that an annotated release uses the same scene assembly observations."""
    directory, index, base = _read_assembly(root, row)
    event_ref = row["ball_events"]["component"]
    base_ref = index["artifacts"]["scene_assembly"]
    source = index["source_sha256"]
    if index["artifacts"]["event_detection"] != event_ref:
        raise ValueError(f"{row['clip_id']}: scene component identity mismatch")
    annotation_component = read_component_descriptor(
        directory, event_ref, node="event_detection", source_sha256=source
    )
    names = (*_BALL_COLUMNS, *(_PLAYER_COLUMNS if with_players else ()), *extra_columns)
    payload = base["payload"]
    if annotation_component["dependencies"].get("scene") != base_ref or any(
        base["arrays"][payload[name]["array"]]["sha256"]
        != annotation_component["arrays"][annotation_component["payload"][name]["array"]]["sha256"]
        for name in names
    ):
        raise ValueError(
            f"{row['clip_id']}: event observation lineage differs from scene assembly"
        )
    return _decode_observations(directory, index, base, row, names)


def oracle_events(clip: AnnotatedClip) -> tuple[GeometryEvent, ...]:
    return tuple(
        GeometryEvent(
            event.source_event_id,
            event.frame,
            event.kind,
            event.subtype,
            event.frame_uncertainty,
            event.court_side or 0,
            event.status,
            in_point=event.in_point,
            excluded_reason=event.excluded_reason,
        )
        for event in clip.events
    )


@dataclass(frozen=True, slots=True)
class AutomaticEvents:
    events: tuple[BallEvent, ...]
    coverage: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class AutomaticPointEvents:
    events: tuple[GeometryEvent, ...]
    retry_candidates: frozenset[str]


def detect_events(scene: HitterScene) -> AutomaticEvents:
    events, coverage = analyze_ball_events(
        scene.ball, scene.ball_valid, scene.fps, players=scene.players
    )
    return AutomaticEvents(tuple(events), coverage)


def auto_event_provenance() -> dict[str, Any]:
    return {
        "source": AUTO_SOURCE,
        "thresholds": asdict(DEFAULT_THRESHOLDS),
        "device": "cpu",
        "numpy_version": np.__version__,
    }


def _shot_side(
    scene: HitterScene, event: BallEvent, fitted: FittedRacketContact | None
) -> int:
    if not UNSUPPORTED_CONTACT.isdisjoint(event.flags):
        return 0
    hitter = estimate_hitter(
        scene, frame=event.frame, frame_uncertainty=0, court_side=0,
        contact_fit=None if fitted is None else fitted.fit,
    )
    if fitted is not None:
        fitted_side: int = fitted_court_side(hitter, fitted.fit)
        return fitted_side
    if hitter.resolution_status == "resolved":
        side = int(hitter.evidence_json["best_contact"]["player_side"])
        if side:
            return side
    # A confident side does not require choosing between two nearby partners.
    # Accept a supported contact away from the net on the ball's own half.
    y = float(scene.ball[event.frame, 1])
    if (
        hitter.resolution_status == "resolved"
        or not ({"player_far", "player_unavailable"} & set(event.flags))
    ) and abs(y) > HITTER_THRESHOLDS.net_zone_m:
        return 1 if y > 0 else -1
    return 0


def _serve_candidate(event: BallEvent, side: int, profile: CourtNetProfile) -> bool:
    _, y, z = cast(list[float], event.features["ball_position_m"])
    _, dy, _ = cast(list[float], event.features["velocity_after_mps"])
    return (
        side * y >= profile.half_length - AUTO_BASELINE_TOLERANCE_M
        and side * dy <= -AUTO_NETWARD_MPS
        and z >= AUTO_SERVE_MIN_HEIGHT_M
    )


def _retry_candidate(event: BallEvent) -> bool:
    _, _, height = cast(list[float], event.features["ball_position_m"])
    vx, vy, _ = cast(list[float], event.features["velocity_before_mps"])
    return hypot(vx, vy) <= AUTO_RETRY_MAX_INCOMING_MPS and (
        height <= AUTO_RETRY_UNDERHAND_MAX_M or height >= AUTO_RETRY_OVERHEAD_MIN_M
    )


def auto_point_settings() -> dict[str, Any]:
    return {
        "hitter_rule_version": HITTER_THRESHOLDS.rule_version,
        "netward_mps": AUTO_NETWARD_MPS,
        "baseline_tolerance_m": AUTO_BASELINE_TOLERANCE_M,
        "serve_min_height_m": AUTO_SERVE_MIN_HEIGHT_M,
        "retry_max_incoming_mps": AUTO_RETRY_MAX_INCOMING_MPS,
        "retry_underhand_max_m": AUTO_RETRY_UNDERHAND_MAX_M,
        "retry_overhead_min_m": AUTO_RETRY_OVERHEAD_MIN_M,
    }


def serve_candidates(
    scene: HitterScene, events: Sequence[BallEvent], profile: CourtNetProfile,
    fitted: Mapping[int, FittedRacketContact],
) -> tuple[tuple[int, int], ...]:
    """Return the frame and court side of every shot that can open a service."""
    return tuple(
        (event.frame, side)
        for event in events
        if event.kind == "shot"
        and (side := _shot_side(scene, event, fitted.get(event.frame)))
        and _serve_candidate(event, side, profile)
    )


def auto_geometry_events(
    scene: HitterScene, events: Sequence[BallEvent], profile: CourtNetProfile,
    fitted: Mapping[int, FittedRacketContact],
) -> AutomaticPointEvents:
    """Adapt the three-class rule without oracle point bounds or contact labels."""
    result: list[GeometryEvent] = []
    started = False
    retries: set[str] = set()
    for event in events:
        # Unsupported hypotheses remain interruptions without becoming
        # geometric contacts that could explain the end of a point.
        rejected = CONTACT_KIND_UNSUPPORTED in event.flags
        anchor = fitted.get(event.frame) if event.kind == "shot" else None
        side = _shot_side(scene, event, anchor) if event.kind == "shot" else 0
        subtype = None
        source_id = f"rule:{event.frame}:{event.kind}"
        if event.kind == "shot" and side and _serve_candidate(event, side, profile):
            if not started:
                subtype = SERVE_SUBTYPES[0]
            elif _retry_candidate(event):
                retries.add(source_id)
        geometry_event = GeometryEvent(
            source_id,
            event.frame,
            event.kind,
            subtype,
            frame_uncertainty=(
                float(CONTACT_TIME_GUARD_FRAMES) if event.kind == "bounce" else 0.0
            ),
            court_side=side,
            status="uncertain" if not UNSUPPORTED_CONTACT.isdisjoint(event.flags) else None,
            in_point=not rejected and (started or event.kind == "shot"),
            excluded_reason=CONTACT_KIND_UNSUPPORTED if rejected else None,
        )
        if anchor is not None:
            geometry_event = replace(anchor, subtype=subtype, court_side=side, status=None)
        started |= subtype is not None
        result.append(geometry_event)
    return AutomaticPointEvents(tuple(result), frozenset(retries))


def generate_automatic_rows(inventory: MatchInventory) -> Iterator[dict[str, Any]]:
    for clip_id in inventory.clips:
        clip = inventory.clip_manifest(clip_id)
        row = unlabeled_match_row(inventory, clip)
        observed = read_unlabeled_observations(inventory.layout.root, row)
        automatic = detect_events(observed.hitter_scene())
        yield {
            "clip_id": clip_id,
            "scene_assembly_sha256": observed.assembly_sha256,
            "fps": observed.fps,
            "frames": observed.frames,
            "coverage_frames": np.flatnonzero(automatic.coverage).tolist(),
            "events": [asdict(event) for event in automatic.events],
        }

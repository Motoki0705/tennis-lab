"""Hitter posture at annotated shot contacts (``shot_pose.v1``).

The definitions, gates and labelling follow the V6 study in
``knowledge/runs/run-meiji-v6-shot-pose``. Features are measured from the
triangulated COCO17 joints of the hitter's SceneResult slot. A value is
returned only when the joints are supported by enough views, the window
around the annotated frame is covered and every candidate contact frame
inside the annotation uncertainty gives a value within the timing gate.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from math import ceil, floor
from typing import TYPE_CHECKING, Any, get_args

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.events import statistically_eligible
from src.tennis_scene.analytics.shot_analysis import stroke_type
from src.tennis_scene.analytics.shot_pose_contract import (
    FEATURE_WINDOW_S,
    MAX_RESIDUAL_1080P_PX,
    MIN_CONFIDENCE,
    MIN_DISTRIBUTION_POINTS,
    MIN_DISTRIBUTION_SHOTS,
    MIN_LEG_BONE_M,
    MIN_SUPPORTING_VIEWS,
    MIN_TORSO_M,
    MIN_WINDOW_COVERAGE,
    SHOT_POSE_FEATURES,
    SKELETON_DECIMALS,
    SKELETON_WINDOW_S,
    TIMING_GATES_DEG,
    ShotPoseBasis,
    ShotPoseFeature,
    ShotPoseMissKind,
    ShotPoseOutcome,
)
from src.tennis_scene.analytics.statistics_attribution import Row
from src.tennis_scene.analytics.statistics_confirmation import ConfirmationRoute
from src.utils.geometry.body_angles import (
    inclination_from_vertical_deg,
    joint_flexion_deg,
)
from src.utils.geometry.reprojection_support import supporting_views
from src.utils.geometry.triangulation import PinholeCamera
from src.utils.schema.player import COCO_KP_IDX

if TYPE_CHECKING:
    from src.tennis_scene.analytics.identity.benchmark import IdentityClip
    from src.tennis_scene.analytics.statistics_inputs import Contact

_TORSO = tuple(COCO_KP_IDX[name] for name in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"))
_LEGS = tuple(
    COCO_KP_IDX[f"{side}_{part}"] for side in ("left", "right") for part in ("hip", "knee", "ankle")
)
FEATURE_JOINTS: dict[ShotPoseFeature, tuple[int, ...]] = {
    "trunk_lean_deg": _TORSO, "knee_flexion_deg": _LEGS,
}
_REVIEWED_SOURCES = frozenset({"human_reviewed", "human_corrected"})
_RALLY_ERRORS: tuple[ShotPoseMissKind, ...] = ("net_error", "out_long", "out_wide", "out_both")
_SCENE_FIELDS = (
    "player_track_ids", "player_observed", "player_frame_global_id_index",
    "player_kp_3d", "player_kp_3d_vis", "human_kp_2d", "human_kp_vis",
    "ball_3d", "ball_3d_valid", "width", "height",
)


def window_frames(frame: int, fps: float, bounds: tuple[float, float]) -> NDArray[np.int64]:
    """Frames whose offset from ``frame`` lies inside ``bounds`` seconds."""
    low, high = bounds
    return frame + np.arange(ceil(low * fps), floor(high * fps) + 1)


@dataclass(frozen=True)
class ShotPoseScene:
    """The SceneResult arrays used by shot pose, with per-joint view support."""

    fps: float
    tracks: NDArray[np.int32]
    observed: NDArray[np.bool_]
    identity: NDArray[np.int32]
    joints: NDArray[np.float32]
    joints_valid: NDArray[np.bool_]
    support: NDArray[np.int64]
    ball: NDArray[np.float32]
    ball_valid: NDArray[np.bool_]
    registry_ids: tuple[str, ...]

    @property
    def frames(self) -> int:
        return int(self.observed.shape[1])

    @classmethod
    def from_arrays(cls, fps: float, arrays: Mapping[str, Any], metadata: Mapping[str, Any]) -> ShotPoseScene:
        tracks = np.asarray(arrays["player_track_ids"])
        players, frames = np.asarray(arrays["player_observed"]).shape
        views = list(metadata["camera_ids"])
        width, height = int(arrays["width"]), int(arrays["height"])
        shapes = {
            "player_observed": ((players, frames), np.bool_),
            "player_frame_global_id_index": ((players, frames), np.int32),
            "player_kp_3d": ((players, frames, 17, 3), np.float32),
            "player_kp_3d_vis": ((players, frames, 17), np.bool_),
            "human_kp_2d": ((players, len(views), frames, 17, 2), np.float32),
            "human_kp_vis": ((players, len(views), frames, 17), np.float32),
            "ball_3d": ((frames, 3), np.float32),
            "ball_3d_valid": ((frames,), np.bool_),
        }
        for name, (shape, dtype) in shapes.items():
            value = np.asarray(arrays[name])
            if value.shape != shape or value.dtype != dtype:
                raise ValueError(f"Shot pose requires {name} with shape {shape} and dtype {np.dtype(dtype)}")
        if tracks.dtype != np.int32 or tracks.shape != (players,) or len(set(tracks.tolist())) != players:
            raise ValueError("Shot pose requires unique int32 player track IDs")
        if metadata.get("normalization") != "image_width_height":
            raise ValueError("Shot pose expects 2D keypoints normalized by image width and height")
        reference = metadata["court_reference"]
        if list(reference["camera_ids"]) != views:
            raise ValueError("Camera calibrations and 2D observations name different views")
        cameras = [
            PinholeCamera(camera, np.asarray(fit["K"], np.float64), np.asarray(fit["R"], np.float64),
                          np.asarray(fit["t"], np.float64))
            for camera, fit in zip(views, reference["camera_fits"], strict=True)
        ]
        joints = np.asarray(arrays["player_kp_3d"])
        pixels = np.asarray(arrays["human_kp_2d"], np.float64) * np.array([width, height], np.float64)
        flags = supporting_views(
            joints, cameras, np.moveaxis(pixels, 1, 0), np.moveaxis(np.asarray(arrays["human_kp_vis"]), 1, 0),
            (width, height), min_confidence=MIN_CONFIDENCE,
            # The study's limit was chosen at 1080 rows and scales with the image height.
            max_residual_px=MAX_RESIDUAL_1080P_PX * height / 1080,
        )
        registry = tuple(metadata["player_identities"]["registry_ids"])
        identity = np.asarray(arrays["player_frame_global_id_index"])
        if identity.min(initial=-1) < -1 or identity.max(initial=-1) >= len(registry):
            raise ValueError("SceneResult frame identities are outside the identity registry")
        return cls(
            fps=float(fps), tracks=tracks, observed=np.asarray(arrays["player_observed"]), identity=identity,
            joints=joints, joints_valid=np.asarray(arrays["player_kp_3d_vis"]), support=flags.sum(axis=0),
            ball=np.asarray(arrays["ball_3d"]), ball_valid=np.asarray(arrays["ball_3d_valid"]),
            registry_ids=registry,
        )

    @classmethod
    def read(cls, clip: IdentityClip) -> ShotPoseScene:
        metadata = clip.metadata.read_json()
        with clip.open_archive() as archive:
            arrays = {name: archive[name] for name in _SCENE_FIELDS}
        return cls.from_arrays(clip.fps, arrays, metadata)


def feature_signals(joints: NDArray[np.floating]) -> dict[ShotPoseFeature, NDArray[np.float64]]:
    """Per-frame feature values of ``(T, 17, 3)`` joints; NaN marks degenerate geometry."""
    hips = joints[:, [COCO_KP_IDX["left_hip"], COCO_KP_IDX["right_hip"]]].mean(axis=1)
    shoulders = joints[:, [COCO_KP_IDX["left_shoulder"], COCO_KP_IDX["right_shoulder"]]].mean(axis=1)
    knees = [
        joint_flexion_deg(
            *(joints[:, COCO_KP_IDX[f"{side}_{part}"]] for part in ("hip", "knee", "ankle")),
            min_bone_m=MIN_LEG_BONE_M,
        )
        for side in ("left", "right")
    ]
    return {
        "trunk_lean_deg": inclination_from_vertical_deg(hips, shoulders, min_length_m=MIN_TORSO_M),
        # A missing or degenerate knee makes the mean NaN: both knees are required.
        "knee_flexion_deg": np.mean(knees, axis=0),
    }


def sample_window(
    signal: NDArray[np.float64], frame: int, fps: float, mask: NDArray[np.bool_],
) -> tuple[float | None, str | None, float | None]:
    """Median over the feature window, its hold reason and the window coverage."""
    valid = mask & np.isfinite(signal)
    if not (0 <= frame < len(valid) and valid[frame]):
        return None, "contact_input_missing", None
    window = window_frames(frame, fps, FEATURE_WINDOW_S)
    inside = window[(window >= 0) & (window < len(valid))]
    available = valid[inside]
    coverage = float(available.sum() / len(window))
    if coverage < MIN_WINDOW_COVERAGE:
        return None, "window_input_missing", coverage
    return float(np.median(signal[inside[available]])), None, coverage


@dataclass(frozen=True)
class FeatureResult:
    value: float | None
    missing_reason: str | None
    quality: dict[str, Any]


def measure_feature(
    signal: NDArray[np.float64], frame: int, fps: float, raw: NDArray[np.bool_],
    supported: NDArray[np.bool_], uncertainty: int, gate_deg: float,
) -> FeatureResult:
    """Apply the view support, window and timing gates to one feature."""
    value, reason, coverage = sample_window(signal, frame, fps, supported)
    _, raw_reason, _ = sample_window(signal, frame, fps, raw)
    anchors = [sample_window(signal, frame + step, fps, supported)[0] for step in range(-uncertainty, uncertainty + 1)]
    available = [anchor for anchor in anchors if anchor is not None]
    spread = (
        max(abs(anchor - value) for anchor in available)
        if value is not None and len(available) == len(anchors) else None
    )
    quality = {
        "annotation_value_deg": value,
        "window_coverage": coverage,
        "timing_anchors": len(anchors),
        "timing_anchors_available": len(available),
        "timing_spread_deg": spread,
    }
    if reason is not None:
        # Name the observation that fails first: the joints themselves, then their views.
        return FeatureResult(None, raw_reason or "weak_views", quality)
    if spread is None:
        return FeatureResult(None, "timing_window_incomplete", quality)
    if spread > gate_deg:
        return FeatureResult(None, "timing_sensitivity_exceeded", quality)
    return FeatureResult(value, None, quality)


@dataclass(frozen=True)
class PoseMeasurement:
    features: dict[ShotPoseFeature, FeatureResult]
    skeleton: dict[str, Any] | None
    missing_reason: str | None
    scene_player_id: str | None


def _rounded(point: NDArray[np.floating]) -> list[float]:
    return [round(float(value), SKELETON_DECIMALS) for value in point]


def measure_pose(scene: ShotPoseScene, slot: int, frame: int, uncertainty: int | None) -> PoseMeasurement:
    """Features and the windowed skeleton of one slot at an annotated contact frame."""
    if not 0 <= frame < scene.frames:
        raise ValueError("Shot pose contact frame is outside the SceneResult timeline")
    identity = scene.identity[slot]
    if identity[frame] < 0:
        return _held("scene_identity_unknown")
    # Frames of another person in the same slot are not the hitter.
    same = (identity == identity[frame]) & scene.observed[slot]
    real = scene.joints_valid[slot] & same[:, None]
    shown = real & (scene.support[slot] >= MIN_SUPPORTING_VIEWS)
    joints = scene.joints[slot].astype(np.float64)
    frames = window_frames(frame, scene.fps, SKELETON_WINDOW_S)
    frames = frames[(frames >= 0) & (frames < scene.frames)]
    skeleton = {
        "start_frame": int(frames[0]),
        "frames": [
            [_rounded(joints[t, j]) if shown[t, j] else None for j in range(joints.shape[1])]
            for t in frames
        ],
        "ball": [_rounded(scene.ball[t]) if scene.ball_valid[t] else None for t in frames],
    }
    registry = scene.registry_ids[int(identity[frame])]
    if uncertainty is None:
        return PoseMeasurement(
            {name: FeatureResult(None, "contact_timing_uncertainty_missing", {}) for name in SHOT_POSE_FEATURES},
            skeleton, None, registry,
        )
    if uncertainty < 0:
        raise ValueError("Annotation frame uncertainty must be non-negative")
    signals = feature_signals(joints)
    features = {}
    for name in SHOT_POSE_FEATURES:
        needed = list(FEATURE_JOINTS[name])
        raw = real[:, needed].all(-1)
        supported = shown[:, needed].all(-1)
        features[name] = measure_feature(
            signals[name], frame, scene.fps, raw, supported, uncertainty, TIMING_GATES_DEG[name],
        )
    return PoseMeasurement(features, skeleton, None, registry)


def _held(reason: str) -> PoseMeasurement:
    return PoseMeasurement(
        {name: FeatureResult(None, reason, {}) for name in SHOT_POSE_FEATURES}, None, reason, None,
    )


@dataclass(frozen=True)
class OutcomeLabel:
    outcome: ShotPoseOutcome
    basis: ShotPoseBasis | None
    miss_kind: ShotPoseMissKind | None
    held_reason: str | None
    evidence: dict[str, Any]


def outcome_label(contact: Contact | None, event: Row) -> OutcomeLabel:
    """Success, miss or held by the study's rule; the point result is not used."""
    if contact is None:
        return OutcomeLabel("held", None, None, "canonical_contact_missing", {
            "routes": [], "sources": [], "immediate": None, "outcome_gt_label_ids": [],
        })
    routes = {str(route) for route in contact.immediate_routes}
    sources = {view.immediate_source for view in contact.views if view.immediate_source}
    evidence = {
        "routes": sorted(routes),
        "sources": sorted(sources),
        "immediate": contact.immediate,
        "outcome_gt_label_ids": [str(ref.label_id) for ref in contact.outcome_gt],
    }
    ineligible = contact.exclusion or contact.eligibility_reason
    if ineligible is not None or event["status"] != "certain":
        return OutcomeLabel("held", None, None, ineligible or "contact_not_certain", evidence)
    immediate = contact.immediate
    reviewed = bool(sources) and sources <= _REVIEWED_SOURCES
    if (event["subtype"] or "").startswith("serve_"):
        if reviewed and any(route.startswith("outcome_gt_serve_") for route in routes):
            if immediate == "in":
                return OutcomeLabel("success", "reviewed_serve_in", None, None, evidence)
            if immediate == "fault":
                return OutcomeLabel("miss", "reviewed_serve_fault", "serve_fault", None, evidence)
    else:
        if immediate == "legal" and routes == {ConfirmationRoute.CONTINUED_PLAY.value}:
            return OutcomeLabel("success", "continued_play", None, None, evidence)
        if reviewed and routes == {ConfirmationRoute.GT_TERMINAL.value}:
            if immediate == "legal":
                return OutcomeLabel("success", "reviewed_unreturned", None, None, evidence)
            for kind in _RALLY_ERRORS:
                if immediate == kind:
                    return OutcomeLabel("miss", "reviewed_terminal_error", kind, None, evidence)
    return OutcomeLabel("held", None, None, "outcome_unconfirmed", evidence)


@dataclass(frozen=True)
class HitterSlot:
    slot: int | None
    track: int | None
    reason: str | None
    estimate_id: int | None


def hitter_slot(attribution: Row | None, hitter: Row | None) -> HitterSlot:
    if attribution is None or hitter is None:
        return HitterSlot(None, None, "hitter_estimate_missing", None)
    if attribution["identity_missing_reason"] == "hitter_scene_lineage_mismatch":
        return HitterSlot(None, None, "hitter_scene_lineage_mismatch", hitter["id"])
    if hitter["resolution_status"] != "resolved":
        return HitterSlot(None, None, "hitter_unresolved", hitter["id"])
    if hitter["local_player_index"] is None or hitter["local_player_id"] is None:
        return HitterSlot(None, None, "hitter_track_missing", hitter["id"])
    return HitterSlot(int(hitter["local_player_index"]), int(hitter["local_player_id"]), None, hitter["id"])


def _point_key(row: Row) -> str:
    return f"p-{row['point_id']}" if row["point_id"] is not None else f"held-clip-{row['clip_id']}"


def shot_pose_rows(
    tables: Mapping[str, list[Row]],
    contacts: Iterable[Contact],
    scenes: Callable[[Row], ShotPoseScene],
) -> tuple[list[Row], int]:
    """One row per canonical shot contact, and the number of secondary views left out.

    ``scenes`` reads the pinned SceneResult of a clip row. It is called once per
    clip that has an eligible shot.
    """
    by_event = {view.id: contact for contact in contacts for view in contact.views}
    attributions = {row["ball_event_id"]: row for row in tables.get("shot_attributions", ())}
    hitters = {row["id"]: row for row in tables["shot_hitter_estimates"]}
    clips = {row["id"]: row for row in tables["clips"]}
    events = defaultdict(list)
    for event in tables["ball_events"]:
        if event["kind"] == "shot" and statistically_eligible(event) and event["in_point"]:
            events[event["clip_id"]].append(event)
    rows: list[Row] = []
    secondary = 0
    for clip_id in sorted(events):
        clip = clips[clip_id]
        scene = scenes(clip)
        for event in sorted(events[clip_id], key=lambda row: (row["frame"], row["id"])):
            contact = by_event.get(event["id"])
            if contact is not None and contact.id != event["id"]:
                # The contact's row uses its primary view, like the shot list.
                secondary += 1
                continue
            attribution = attributions.get(event["id"])
            estimate = hitters.get(attribution["hitter_estimate_id"]) if attribution else None
            hitter = hitter_slot(attribution, estimate)
            if hitter.slot is not None and (
                not 0 <= hitter.slot < len(scene.tracks) or int(scene.tracks[hitter.slot]) != hitter.track
            ):
                raise ValueError(f"Hitter slot and SceneResult track disagree for event {event['id']}")
            pose = (
                measure_pose(scene, hitter.slot, int(event["frame"]), event["frame_uncertainty"])
                if hitter.slot is not None else _held(hitter.reason or "hitter_unresolved")
            )
            label = outcome_label(contact, event)
            features = pose.features
            rows.append({
                "match_context_id": clip["match_context_id"],
                "clip_id": clip_id,
                "point_id": contact.point_id if contact is not None else event["point_id"],
                "ball_event_id": event["id"],
                "frame": int(event["frame"]),
                "frame_uncertainty": event["frame_uncertainty"],
                "subtype": event["subtype"],
                "stroke": stroke_type(event["subtype"]),
                "hitter_slot": hitter.slot,
                "local_track_id": hitter.track,
                "player_id": contact.player if contact is not None else (
                    attribution["global_player_id"] if attribution else None
                ),
                "side": contact.team if contact is not None else None,
                "pose_missing_reason": pose.missing_reason,
                "outcome": label.outcome,
                "outcome_basis": label.basis,
                "miss_kind": label.miss_kind,
                "outcome_held_reason": label.held_reason,
                "trunk_lean_deg": features["trunk_lean_deg"].value,
                "trunk_lean_missing_reason": features["trunk_lean_deg"].missing_reason,
                "knee_flexion_deg": features["knee_flexion_deg"].value,
                "knee_flexion_missing_reason": features["knee_flexion_deg"].missing_reason,
                "quality_json": {name: result.quality for name, result in features.items()},
                "skeleton_json": pose.skeleton,
                "evidence_json": {
                    "source_event_id": event["source_event_id"],
                    "event_status": event["status"],
                    "hitter_estimate_id": str(hitter.estimate_id) if hitter.estimate_id is not None else None,
                    "hitter_missing_reason": hitter.reason,
                    "scene_player_id": pose.scene_player_id,
                    "outcome": label.evidence,
                },
            })
    return rows, secondary


def _quartiles(values: list[float]) -> dict[str, float]:
    # NumPy's default linear interpolation, as in the study.
    quartiles = np.asarray(np.percentile(np.asarray(values, np.float64), [25.0, 50.0, 75.0]), np.float64)
    return {"q1": float(quartiles[0]), "median": float(quartiles[1]), "q3": float(quartiles[2])}


def _feature_summary(rows: list[Row], name: ShotPoseFeature) -> Row:
    measured = [row for row in rows if row[name] is not None]
    points = {_point_key(row) for row in measured}
    if len(measured) < MIN_DISTRIBUTION_SHOTS:
        hold: str | None = "fewer_than_min_shots"
    elif len(points) < MIN_DISTRIBUTION_POINTS:
        hold = "fewer_than_min_points"
    else:
        hold = None
    values = [float(row[name]) for row in measured]
    example = None
    if measured:
        median = float(np.median(values))
        # A stored skeleton is exactly a row without a pose missing reason.
        drawable = [row for row in measured if row["pose_missing_reason"] is None]
        if drawable:
            example = min(drawable, key=lambda row: (abs(float(row[name]) - median), row["ball_event_id"]))
    return {
        "count": len(measured),
        "point_count": len(points),
        "distribution": _quartiles(values) if hold is None else None,
        "distribution_hold_reason": hold,
        "missing_by_reason": dict(sorted(Counter(
            row[f"{name.removesuffix('_deg')}_missing_reason"] for row in rows if row[name] is None
        ).items())),
        "example_ball_event_id": example["ball_event_id"] if example is not None else None,
    }


def shot_pose_groups(rows: Iterable[Row]) -> list[Row]:
    """Per player, stroke and labelled outcome, with each miss kind as its own group.

    Held outcomes and rows without a player or stroke form no group.
    """
    groups: dict[tuple[str, str, ShotPoseOutcome, ShotPoseMissKind | None], list[Row]] = defaultdict(list)
    for row in rows:
        if row["player_id"] is None or row["stroke"] is None or row["outcome"] == "held":
            continue
        groups[row["player_id"], row["stroke"], row["outcome"], None].append(row)
        if row["outcome"] == "miss":
            groups[row["player_id"], row["stroke"], "miss", row["miss_kind"]].append(row)
    outcome_order = {name: index for index, name in enumerate(get_args(ShotPoseOutcome))}
    kind_order = {name: index for index, name in enumerate(get_args(ShotPoseMissKind))}
    return [
        {
            "player_id": player, "stroke": stroke, "outcome": outcome, "miss_kind": kind,
            "shot_count": len(members),
            "point_count": len({_point_key(row) for row in members}),
            "features": {name: _feature_summary(members, name) for name in SHOT_POSE_FEATURES},
        }
        for (player, stroke, outcome, kind), members in sorted(
            groups.items(),
            key=lambda item: (item[0][0], item[0][1], outcome_order[item[0][2]],
                              -1 if item[0][3] is None else kind_order[item[0][3]]),
        )
    ]


def shot_pose_coverage(rows: Iterable[Row]) -> Row:
    rows = tuple(rows)
    return {
        "shots": len(rows),
        "by_outcome": dict(sorted(Counter(row["outcome"] for row in rows).items())),
        "outcome_held_by_reason": dict(sorted(Counter(
            row["outcome_held_reason"] for row in rows if row["outcome"] == "held"
        ).items())),
        "pose_missing_by_reason": dict(sorted(Counter(
            row["pose_missing_reason"] for row in rows if row["pose_missing_reason"] is not None
        ).items())),
        "features": {
            name: {
                "with_value": sum(row[name] is not None for row in rows),
                "missing_by_reason": dict(sorted(Counter(
                    row[f"{name.removesuffix('_deg')}_missing_reason"] for row in rows if row[name] is None
                ).items())),
            }
            for name in SHOT_POSE_FEATURES
        },
    }

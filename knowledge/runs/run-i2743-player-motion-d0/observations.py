"""Attribute missing mesh frames using the pinned detection and tracking lineage."""

from typing import Any

import numpy as np
from geometry import TORSO
from inputs import Artifact

from src.tennis_scene.multiview_pose.schema import RowRejection

GAP_CAUSES = (
    "visible_mesh",
    "01_detector_support",
    "02_identity_association",
    "03_triangulation_support",
    "04_body_segment",
    "05_placement_rejected",
    "06_scene_or_display",
    "unresolved_upstream",
)
# Diagnostic proximity gates, not C1/C2 adoption thresholds.
MAX_TORSO_MATCH_M = 0.45
MAX_ANCHOR_GAP_S = 0.50
MAX_ONE_SIDED_FRAMES = 5
LOW_SAVED_SCORE = 0.50


def stage_timeline(
    ids: np.ndarray, source_rows: np.ndarray, candidates: Artifact, tracks: Artifact
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    p_count, frames, _ = source_rows.shape
    tr = tracks.arrays(
        tracks.payload,
        "frame_offsets",
        "track_ids",
        "candidate_indices",
        "source_rows",
        "frame_ambiguous",
        "id_ambiguous",
        "event",
        "temporal_margin",
        "torso_m",
        "end_frames",
        "end_reasons",
    )
    ca = candidates.arrays(
        candidates.payload,
        "frame_offsets",
        "source_rows",
        "positions_m",
        "joint_valid",
        "ambiguous",
    )
    if len(ca["frame_offsets"]) != frames + 1 or len(tr["frame_offsets"]) != frames + 1:
        raise ValueError("Upstream artifact frame axis differs")
    tf = np.repeat(np.arange(frames), np.diff(tr["frame_offsets"]))
    selected = np.isin(tr["track_ids"], ids)
    player, frame = np.searchsorted(ids, tr["track_ids"][selected]), tf[selected]
    shape = (p_count, frames)
    values = {
        "track_present": np.zeros(shape, bool),
        "track_observed": np.zeros(shape, bool),
        "track_event": np.zeros(shape, np.uint8),
        "frame_ambiguous": np.zeros(shape, bool),
        "id_ambiguous": np.zeros(shape, bool),
        "temporal_margin": np.full(shape, np.nan, np.float32),
        "track_candidate": np.full(shape, -1),
        "fragment_join": np.zeros(shape, bool),
        "torso_measured_m": np.full((*shape, 3), np.nan, np.float32),
    }
    values["track_present"][player, frame] = True
    indices = tr["candidate_indices"][selected]
    values["track_observed"][player, frame] = indices >= 0
    values["track_candidate"][player, frame] = indices
    for name in ("frame_ambiguous", "id_ambiguous"):
        values[name][player, frame] = tr[name][selected]
    values["track_event"][player, frame] = tr["event"][selected]
    margin = tr["temporal_margin"][selected]
    values["temporal_margin"][player, frame] = np.where(margin >= 0, margin, np.nan)
    observed = indices >= 0
    values["torso_measured_m"][player[observed], frame[observed]] = tr["torso_m"][
        selected
    ][observed]
    packed_rows = np.full_like(source_rows, -1)
    packed_rows[player[observed], frame[observed]] = tr["source_rows"][selected][
        observed
    ]
    obs_indices = indices[observed]
    obs_frames = frame[observed]
    if (
        not np.array_equal(source_rows, packed_rows)
        or not np.array_equal(
            ca["source_rows"][obs_indices], source_rows[player[observed], obs_frames]
        )
        or np.any(obs_indices < ca["frame_offsets"][obs_frames])
        or np.any(obs_indices >= ca["frame_offsets"][obs_frames + 1])
    ):
        raise ValueError(
            "The imported 2D rows disagree with the candidate and tracking pins"
        )
    values["tracking_end_frame"] = np.broadcast_to(tr["end_frames"][ids, None], shape)
    values["tracking_end_reason"] = np.broadcast_to(tr["end_reasons"][ids, None], shape)
    joins = tracks.doc["provenance"]["fragment_integration"]["slots"]
    for slot in joins:
        p = np.searchsorted(ids, slot["track_id"])
        if p >= p_count or ids[p] != slot["track_id"]:
            raise ValueError("Integrated slot does not have a scene player ID")
        for join in slot["joins"]:
            # The scene join includes the arrival frame.
            start = join["last_observed_frame"]
            stop = join["first_observed_frame"]
            values["fragment_join"][p, start + 1 : stop + 1] = True
    ca["owner"] = np.full(len(ca["positions_m"]), -1, np.int64)
    assigned = tr["candidate_indices"] >= 0
    ca["owner"][tr["candidate_indices"][assigned]] = tr["track_ids"][assigned]
    torso = ca["positions_m"][:, TORSO, :]
    mask = ca["joint_valid"][:, TORSO]
    ca["torso_m"] = np.sum(np.where(mask[..., None], torso, 0), axis=1) / np.maximum(
        mask.sum(1, keepdims=True), 1
    )
    return values, ca


def body_timeline(
    ids: np.ndarray,
    frames: int,
    body: Artifact,
    diagnostics: dict[str, Any],
) -> dict[str, np.ndarray]:
    shape = (len(ids), frames)
    values = {
        "body_segment": np.full(shape, -1),
        "body_source_camera": np.full(shape, -1),
        "body_sample": np.zeros(shape, bool),
        "body_segment_frames": np.zeros(shape, np.int32),
        "body_sample_left": np.full(shape, -1),
        "body_sample_right": np.full(shape, -1),
    }
    found = []
    for person in body.payload["bodies"]:
        identity = person["person_id"]
        p = np.searchsorted(ids, identity)
        if p >= len(ids) or ids[p] != identity or identity in found:
            raise ValueError("Invalid source body ID")
        found.append(identity)
        camera = person["camera_id"]
        values["body_source_camera"][p] = int(camera.removeprefix("cam"))
        for number, segment in enumerate(person["segments"]):
            samples = body.array(segment["source_frames"])
            start, stop = int(samples[0]), int(samples[-1]) + 1
            if (
                np.any(values["body_segment"][p, start:stop] >= 0)
                or start < 0
                or stop > frames
                or np.any(np.diff(samples) <= 0)
            ):
                raise ValueError("Overlapping or invalid source body segment")
            values["body_segment"][p, start:stop] = number
            values["body_segment_frames"][p, start:stop] = stop - start
            values["body_sample"][p, samples] = True
            dense = np.arange(start, stop)
            values["body_sample_left"][p, start:stop] = samples[
                np.searchsorted(samples, dense, side="right") - 1
            ]
            values["body_sample_right"][p, start:stop] = samples[
                np.searchsorted(samples, dense)
            ]
            if not any(
                x["identity"] == identity
                and x["camera_id"] == camera
                and x["start_frame"] == start
                and x["end_frame"] == stop
                for x in diagnostics["segments"]
            ):
                raise ValueError("Placement and body recovery segment timelines differ")
    return values


def torso_anchor(measured: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Short-range location for diagnosis, kept separate from measured states."""
    expected = measured.copy()
    anchor_kind = np.zeros(measured.shape[:2], np.uint8)
    for player, position in enumerate(measured):
        observed = np.flatnonzero(np.isfinite(position).all(-1))
        anchor_kind[player, observed] = 1
        for frame in np.flatnonzero(~np.isfinite(position).all(-1)):
            k = np.searchsorted(observed, frame)
            left = int(observed[k - 1]) if k else None
            right = int(observed[k]) if k < len(observed) else None
            if (
                left is not None
                and right is not None
                and right - left - 1 <= round(MAX_ANCHOR_GAP_S * fps)
            ):
                alpha = (frame - left) / (right - left)
                expected[player, frame] = (1 - alpha) * position[
                    left
                ] + alpha * position[right]
                anchor_kind[player, frame] = 2
            else:
                near = min(
                    (f for f in (left, right) if f is not None),
                    key=lambda f: abs(f - frame),
                    default=None,
                )
                if near is not None and abs(near - frame) <= MAX_ONE_SIDED_FRAMES:
                    expected[player, frame] = position[near]
                    anchor_kind[player, frame] = 3
    return expected, anchor_kind


def detector_evidence(
    source_rows: np.ndarray,
    uv: np.ndarray,
    confidence: np.ndarray,
    files: list[tuple[Artifact, Artifact]],
    candidates: Artifact,
    projected: np.ndarray,
    front: np.ndarray,
    size: tuple[int, int],
) -> dict[str, np.ndarray]:
    # Candidate identities are unknown in this search. It probes a local 2D
    # neighbourhood of the known track and keeps the ambiguity visible.
    obs_offsets = candidates.payload["detection_offsets"]
    reject_codes = candidates.payload["row_rejection_codes"]
    shape = source_rows.shape
    score = np.full(shape, np.nan, np.float32)
    selected_box = np.full((*shape, 4), np.nan, np.float32)
    near_count = np.zeros(shape, np.uint16)
    near_low_count = np.zeros(shape, np.uint16)
    near_best_row = np.full(shape, -1, np.int64)
    near_best_score = np.full(shape, np.nan, np.float32)
    near_reason = np.full(shape, -1, np.int16)
    gate = np.zeros(shape[-1], np.float64)
    for v, (det, pose) in enumerate(files):
        arr = det.arrays(
            det.payload, "frame_offsets", "boxes_xyxy", "confidence", "source_rows"
        )
        poses = pose.arrays(pose.payload, "frame_offsets", "keypoints", "source_rows")
        offsets, boxes, conf = (
            arr["frame_offsets"],
            arr["boxes_xyxy"],
            arr["confidence"],
        )
        codes = candidates.array(reject_codes[v])
        if (
            not np.array_equal(offsets, candidates.array(obs_offsets[v]))
            or not np.array_equal(offsets, poses["frame_offsets"])
            or not np.array_equal(arr["source_rows"], poses["source_rows"])
            or not np.array_equal(arr["source_rows"], np.arange(len(boxes)))
            or len(codes) != len(boxes)
        ):
            raise ValueError("Detector, pose and candidate row axes differ")
        gate[v] = det.doc["identity"]["settings"]["models"]["detector"]["settings"][
            "runtime"
        ]["confidence"]
        p, t = np.nonzero(source_rows[..., v] >= 0)
        rows = source_rows[p, t, v]
        if (
            np.any(rows < offsets[t])
            or np.any(rows >= offsets[t + 1])
            or not np.array_equal(poses["keypoints"][rows, :, :2], uv[p, t, v])
            or not np.array_equal(
                np.clip(poses["keypoints"][rows, :, 2], 0, 1), confidence[p, t, v]
            )
        ):
            raise ValueError(
                "Frozen 2D coordinates do not match their exact ViTPose rows"
            )
        score[p, t, v] = conf[rows]
        selected_box[p, t, v] = boxes[rows]
        valid = front[..., v] & np.isfinite(projected[..., v, :]).all(-1)
        for p0, t0 in zip(*np.nonzero(valid), strict=True):
            pix = projected[p0, t0, v]
            if np.any(pix < 0) or np.any(pix >= size):
                continue
            start, stop = offsets[t0 : t0 + 2]
            rectangle = boxes[start:stop]
            center = (rectangle[:, 2:] + rectangle[:, :2]) / 2
            box_size = np.maximum(rectangle[:, 2:] - rectangle[:, :2], 1)
            # Use centre proximity so large boxes crossing the projection do not
            # count solely because they contain a pixel at the edge.
            relative = np.abs(center - pix) / box_size
            nearby = np.flatnonzero((relative[:, 0] <= 0.48) & (relative[:, 1] <= 0.48))
            if not len(nearby):
                continue
            near_count[p0, t0, v] = len(nearby)
            near_low_count[p0, t0, v] = np.count_nonzero(
                conf[start + nearby] < LOW_SAVED_SCORE
            )
            best = start + nearby[np.argmin(np.linalg.norm(relative[nearby], axis=-1))]
            near_best_row[p0, t0, v] = best
            near_best_score[p0, t0, v] = conf[best]
            near_reason[p0, t0, v] = codes[best]
    return {
        "detector_score": score,
        "detector_box_xyxy": selected_box,
        "detector_gate": gate,
        "near_detector_count": near_count,
        "near_retained_score_below_050": near_low_count,
        "near_best_detector_score": near_best_score,
        "near_best_detector_row": near_best_row,
        "near_best_row_rejection": near_reason,
    }


def nearby_3d(
    missing: np.ndarray,
    expected: np.ndarray,
    candidates: dict[str, np.ndarray],
    minimum_joints: int,
    near_detector_row: np.ndarray,
) -> dict[str, np.ndarray]:
    matched = np.full(missing.shape, -1)
    distance = np.full(missing.shape, np.nan)
    owner = np.full(missing.shape, -1)
    nearby_count = np.zeros(missing.shape, np.int32)
    for p, t in zip(*np.nonzero(missing & np.isfinite(expected).all(-1)), strict=True):
        start, stop = candidates["frame_offsets"][t : t + 2]
        delta = np.linalg.norm(
            candidates["torso_m"][start:stop] - expected[p, t], axis=-1
        )
        src = candidates["source_rows"][start:stop]
        consistent = (src >= 0) & (src == near_detector_row[p, t])
        viable = (
            (delta <= MAX_TORSO_MATCH_M)
            & (candidates["joint_valid"][start:stop].sum(-1) >= minimum_joints)
            & (consistent.sum(-1) >= 2)
        )
        matches = np.flatnonzero(viable)
        nearby_count[p, t] = len(matches)
        if len(matches):
            best = matches[np.argmin(delta[matches])]
            row = start + best
            matched[p, t], distance[p, t], owner[p, t] = (
                row,
                delta[best],
                candidates["owner"][row],
            )
    return {
        "near_candidate": matched,
        "near_candidate_distance_m": distance,
        "near_candidate_track_id": owner,
        "near_candidate_count": nearby_count,
    }


def attribute_mesh_loss(table: dict[str, np.ndarray], min_joints: int) -> np.ndarray:
    """First evidenced stage per frame; unlinked detector hypotheses remain provisional."""
    observed = table["track_observed"]
    mesh = table["mesh_valid"]
    assigned = table["placed_mesh_valid"]
    enough = table["num_measured_joints"] >= min_joints
    cause = np.full(mesh.shape, 7, np.uint8)
    cause[~mesh & assigned] = 6
    lost = ~mesh & ~assigned
    cause[lost & observed & enough & (table["body_segment"] >= 0)] = 5
    cause[lost & observed & enough & (table["body_segment"] < 0)] = 4
    cause[lost & observed & ~enough] = 3
    unobserved = lost & ~observed
    near_views = (table["near_detector_count"] > 0).sum(-1)
    enough_visible = table["torso_in_image"].sum(-1) >= 2
    reliable_anchor = table["torso_anchor_kind"] == 2
    supported = unobserved & reliable_anchor & enough_visible
    conflict = (table["near_best_row_rejection"] == RowRejection.CONFLICT).any(-1)
    cause[supported & (near_views < 2)] = 1
    cause[supported & (near_views >= 2)] = 3
    cause[
        unobserved
        & ((table["near_candidate"] >= 0) | (supported & (near_views >= 2) & conflict))
    ] = 2
    cause[mesh] = 0
    return cause

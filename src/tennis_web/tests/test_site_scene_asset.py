"""The public site's rally asset: placement, packing and input pinning."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.tennis_web.site.scripts.export_scene_asset import (
    ATTRIBUTION_NAME,
    BODY_MODEL_SHA256,
    DEFAULT_CONFIG,
    HEAD_JOINT,
    SCHEMA,
    V6_MANIFEST_SHA256,
    ExportConfig,
    SceneWindow,
    attribution_text,
    build_asset,
    face_vertex_ids,
    farthest_point_indices,
    load_window,
    write_asset,
)
from src.utils.paths import PROJECT_ROOT

pytestmark = pytest.mark.unit

SITE = PROJECT_ROOT / "src/tennis_web/site"
NO_FACE: NDArray[np.int64] = np.array([], np.int64)
# SMPL keypoint vertices of the smplx package (smplx/vertex_ids.py, "smplh").
SMPL_NOSE, SMPL_LEFT_EYE, SMPL_RIGHT_EYE = 332, 2800, 6260
SMPL_LEFT_EAR, SMPL_RIGHT_EAR = 583, 4071


def _window(*, frames: int = 5, players: int = 2, vertices: int = 4) -> SceneWindow:
    rng = np.random.default_rng(7)
    local = rng.uniform(-0.8, 0.8, size=(players, frames, vertices, 3)).astype(
        np.float32
    )
    position: NDArray[np.float32] = np.zeros((players, frames, 3), np.float32)
    position[0, :, 0] = np.arange(frames) * 0.5 - 3.0
    position[1, :, 1] = 9.0 + np.arange(frames) * 0.25
    position[:, :, 2] = 0.9
    yaw: NDArray[np.float32] = np.zeros((players, frames), np.float32)
    yaw[1] = np.pi / 2
    ball = np.stack(
        [np.arange(frames) * 1.1, -np.arange(frames) * 2.0, 0.5 + np.arange(frames)],
        axis=1,
    )
    return SceneWindow(
        fps=60.0,
        smpl_vertices_local=local,
        smpl_global_orient=np.zeros((players, frames, 3), np.float32),
        player_position=position,
        player_yaw=yaw,
        player_smpl_valid=np.ones((players, frames), bool),
        ball_3d=ball.astype(np.float32),
        ball_3d_valid=np.ones(frames, bool),
        # Window-relative frames: before the window, at 3 (between samples), past the end.
        ball_event_frame=np.array([-2, 3, 4, 7], np.int32),
        ball_event_kind=np.array([0, 1, 0, 1], np.uint8),
    )


def _root_is_vertex_zero(vertices: int) -> NDArray[np.float32]:
    regressor: NDArray[np.float32] = np.zeros((1, vertices), np.float32)
    regressor[0, 0] = 1.0
    return regressor


def _decode(payload: bytes, descriptor: dict) -> tuple[np.ndarray, np.ndarray]:
    body_entry, ball_entry = descriptor["layout"]
    body_count = int(np.prod(body_entry["shape"]))
    body = np.frombuffer(
        payload, "<i2", count=body_count, offset=body_entry["byte_offset"]
    )
    ball = np.frombuffer(
        payload,
        "<i2",
        count=int(np.prod(ball_entry["shape"])),
        offset=ball_entry["byte_offset"],
    )
    return body.reshape(body_entry["shape"]), ball.reshape(ball_entry["shape"])


def test_bodies_are_placed_on_the_court_frame_major_in_millimetres() -> None:
    window = _window()
    config = ExportConfig("video_000/clip_x", 100, 105, stride=2, points_per_body=4)
    asset = build_asset(
        window,
        _root_is_vertex_zero(4),
        config,
        {"clip_id": "video_000/clip_x"},
        NO_FACE,
    )
    body, ball = _decode(asset.payload, asset.descriptor)

    assert body.shape == (3, 2, 4, 3)  # frames 0, 2, 4 of the window
    picked = farthest_point_indices(window.smpl_vertices_local[0, 0], 4)
    for out_frame, frame in enumerate((0, 2, 4)):
        for player in range(2):
            local = window.smpl_vertices_local[player, frame].astype(np.float64)
            centred = local - local[0]
            # SMPL Y-up [x, y, z] -> court Z-up [x, -z, y]; player 1 is turned +90 deg about z.
            court = np.stack([centred[:, 0], -centred[:, 2], centred[:, 1]], axis=1)
            if player == 1:
                court = np.stack([-court[:, 1], court[:, 0], court[:, 2]], axis=1)
            expected = court + window.player_position[player, frame]
            np.testing.assert_allclose(
                body[out_frame, player] / 1000, expected[picked], atol=6e-4
            )
    np.testing.assert_array_equal(ball[:, 0], [0, 2200, 4400])
    np.testing.assert_array_equal(ball[:, 2], [500, 2500, 4500])


def test_descriptor_records_layout_rate_events_and_payload_digest() -> None:
    window = _window()
    config = ExportConfig("video_000/clip_x", 100, 105, stride=2, points_per_body=3)
    asset = build_asset(
        window, _root_is_vertex_zero(4), config, {"clip_id": "c"}, NO_FACE
    )
    descriptor, payload = asset.descriptor, asset.payload

    assert descriptor["schema"] == SCHEMA
    assert descriptor["fps"] == 30.0
    assert descriptor["layout"][1]["byte_offset"] == 3 * 2 * 3 * 3 * 2
    assert descriptor["payload"] == {
        "file": "rally.bin",
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    # Only events inside the sampled span survive, in asset frames (source frame / stride).
    assert [(e["frame"], e["kind"]) for e in descriptor["events"]] == [
        (1.5, "bounce"),
        (2.0, "shot"),
    ]
    assert descriptor["events"][0]["position_m"] == pytest.approx(
        [3.3, -6.0, 3.5], abs=1e-4
    )


def test_the_attribution_ships_beside_the_payload_and_states_the_changes(
    tmp_path: Path,
) -> None:
    window = _window(vertices=6)
    config = ExportConfig("video_000/clip_x", 100, 105, stride=2, points_per_body=3)
    asset = build_asset(
        window, _root_is_vertex_zero(6), config, {}, np.array([5], np.int64)
    )

    assert asset.descriptor["license"] == {
        "body_points": "CC-BY-4.0",
        "attribution": ATTRIBUTION_NAME,
    }
    notice = " ".join(asset.attribution.split())
    assert (
        "adapted from SMPL-X Body and SMPL Body, courtesy of the Max Planck "
        "Institute for Intelligent Systems" in notice
    )
    assert "https://creativecommons.org/licenses/by/4.0/" in notice
    # The changes follow this export's sampling, not fixed numbers.
    assert (
        "Of its 6 vertices, the 1 of the face (eyes, nose, mouth, cheeks, chin and "
        "forehead) are removed, and of the rest only the positions of 3" in notice
    )
    assert "one of every 2 video frames (30.00 fps)" in notice

    written = write_asset(asset, tmp_path)
    assert [p.name for p in written] == ["rally.bin", "rally.json", ATTRIBUTION_NAME]
    assert (tmp_path / ATTRIBUTION_NAME).read_text(
        encoding="utf-8"
    ) == asset.attribution


def test_the_face_is_the_head_in_front_of_the_head_joint() -> None:
    v_template: NDArray[np.float64] = np.zeros((6890, 3))
    weights: NDArray[np.float64] = np.zeros((6890, 24))
    weights[:, 0] = 1.0
    head = [10, 11, 12, 13]
    weights[head] = 0.0
    weights[head, HEAD_JOINT] = 1.0
    v_template[10:14, 2] = [0.20, 0.111, 0.109, 0.0]  # 0.20 and 0.111 are in front
    v_template[20, 2] = 0.5  # far in front, but skinned to another joint: not the head
    regressor: NDArray[np.float64] = np.zeros((24, 6890))
    regressor[HEAD_JOINT, 13] = 1.0
    v_template[13, 2] = 0.1  # the head joint sits at z = 0.1; the cut is 1 cm ahead

    assert face_vertex_ids(v_template, weights, regressor).tolist() == [10, 11]
    with pytest.raises(ValueError, match="6890"):
        face_vertex_ids(v_template[:10], weights, regressor)


def test_face_vertices_never_reach_the_payload() -> None:
    window = _window(frames=3, players=2, vertices=6)
    window.smpl_vertices_local[:, :, 5] = [0.0, 0.0, 4.0]  # far out: the first pick
    config = ExportConfig("c", 0, 3, stride=1, points_per_body=5)
    with_face = build_asset(window, _root_is_vertex_zero(6), config, {}, NO_FACE)
    assert 5 in with_face.descriptor["body_vertices"]["kept"]

    asset = build_asset(
        window, _root_is_vertex_zero(6), config, {}, np.array([5], np.int64)
    )
    body, _ = _decode(asset.payload, asset.descriptor)
    vertices = asset.descriptor["body_vertices"]
    assert vertices["face_removed"] == [5]
    assert sorted(vertices["kept"]) == [0, 1, 2, 3, 4]
    # The far-out face vertex would sit ~4 m off the player; nothing does.
    offsets = body / 1000 - window.player_position.transpose(1, 0, 2)[:, :, None]
    assert np.abs(offsets).max() < 2.0

    with pytest.raises(ValueError, match="Cannot pick 5 of 4 points"):
        build_asset(window, _root_is_vertex_zero(6), config, {}, np.array([4, 5]))
    with pytest.raises(ValueError, match="distinct vertex ids below 6"):
        build_asset(window, _root_is_vertex_zero(6), config, {}, np.array([6]))


def test_only_sampled_frames_must_be_valid() -> None:
    window = _window()
    window.player_smpl_valid[1, 1] = False  # skipped by stride 2
    config = ExportConfig("c", 40, 45, stride=2, points_per_body=2)
    build_asset(window, _root_is_vertex_zero(4), config, {}, NO_FACE)

    window.player_smpl_valid[1, 2] = False
    with pytest.raises(
        ValueError, match=r"player_smpl_valid is invalid at source frames \[42\]"
    ):
        build_asset(window, _root_is_vertex_zero(4), config, {}, NO_FACE)

    window = _window()
    window.ball_3d_valid[4] = False
    with pytest.raises(
        ValueError, match=r"ball_3d_valid is invalid at source frames \[44\]"
    ):
        build_asset(window, _root_is_vertex_zero(4), config, {}, NO_FACE)


def test_positions_beyond_the_int16_millimetre_range_are_refused() -> None:
    window = _window()
    window.ball_3d[2, 1] = 40.0
    with pytest.raises(
        ValueError, match="ball_positions exceeds the int16 millimeter range"
    ):
        build_asset(
            window, _root_is_vertex_zero(4), ExportConfig("c", 0, 5, 1, 2), {}, NO_FACE
        )


def test_farthest_point_sampling_spreads_points_deterministically() -> None:
    points = np.array(
        [[0.0, 0, 0], [0.1, 0, 0], [5.0, 0, 0], [-4.0, 0, 0], [0, 3.0, 0]], np.float32
    )
    picked = farthest_point_indices(points, 4)
    # Start nearest the centroid (0.22, 0.6, 0), then always the farthest remaining point.
    assert picked.tolist() == [1, 2, 3, 4]
    with pytest.raises(ValueError):
        farthest_point_indices(points, 6)


def test_a_manifest_other_than_the_pinned_v6_release_is_refused(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(
        json.dumps({"benchmark_id": "meiji_4cam/multiview-v6", "clips": []})
    )
    with pytest.raises(ValueError, match=f"pinned {V6_MANIFEST_SHA256}"):
        load_window(tmp_path, DEFAULT_CONFIG)


def test_the_committed_asset_matches_its_descriptor() -> None:
    descriptor = json.loads(
        (SITE / "public/scene/rally.json").read_text(encoding="utf-8")
    )
    payload = (SITE / "public/scene" / descriptor["payload"]["file"]).read_bytes()

    assert hashlib.sha256(payload).hexdigest() == descriptor["payload"]["sha256"]
    assert descriptor["source"]["manifest_sha256"] == V6_MANIFEST_SHA256
    notice = (SITE / "public/scene" / descriptor["license"]["attribution"]).read_text(
        encoding="utf-8"
    )
    face = descriptor["body_vertices"]["face_removed"]
    assert notice == attribution_text(
        DEFAULT_CONFIG, 6890, len(face), descriptor["fps"]
    )
    assert descriptor["config"] == {
        "clip_id": DEFAULT_CONFIG.clip_id,
        "start_frame": DEFAULT_CONFIG.start_frame,
        "end_frame": DEFAULT_CONFIG.end_frame,
        "stride": DEFAULT_CONFIG.stride,
        "points_per_body": DEFAULT_CONFIG.points_per_body,
    }
    # No face vertex is published: the nose tip and eyes are removed, the ears stay.
    vertices = descriptor["body_vertices"]
    face, kept = set(vertices["face_removed"]), vertices["kept"]
    assert {SMPL_NOSE, SMPL_LEFT_EYE, SMPL_RIGHT_EYE} <= face
    assert not {SMPL_LEFT_EAR, SMPL_RIGHT_EAR} & face
    assert len(kept) == len(set(kept)) == DEFAULT_CONFIG.points_per_body
    assert not face & set(kept)
    assert descriptor["source"]["body_model_sha256"] == BODY_MODEL_SHA256
    body, ball = _decode(payload, descriptor)
    # Placed bodies stand on the court and the ball stays in the air above it.
    assert body[..., 2].min() / 1000 > -0.2 and body[..., 2].max() / 1000 < 2.6
    assert np.abs(ball[:, 0]).max() / 1000 < 8 and np.abs(ball[:, 1]).max() / 1000 < 16
    assert len(payload) < 4 * 1024 * 1024

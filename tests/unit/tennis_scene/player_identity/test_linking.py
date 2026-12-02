"""Assignment, gallery and solver contracts with independent synthetic scores."""

from __future__ import annotations

from dataclasses import replace
from math import cos, radians, sin
from pathlib import Path

import numpy as np
import pytest

from src.tennis_scene.player_identity.descriptors import ClipAppearance
from src.tennis_scene.player_identity.export import (
    GALLERY_FILE,
    LINKS_FILE,
    REGISTRY_FILE,
    write_identity_outputs,
)
from src.tennis_scene.player_identity.gallery import (
    IdentityGallery,
    load_identity_gallery,
)
from src.tennis_scene.player_identity.linking import (
    ClipDescriptors,
    _assign,
    link_players,
)
from src.tennis_scene.player_identity.linking_config import (
    CLIP_CACHED,
    EXPLICIT_CLIP,
    EXTERNAL_REGISTRY,
    FIXED,
    WINDOW_CLUSTERING,
    PlayerIdentityLinkingConfig,
)
from src.utils.checksum import dual_sha256
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.io import write_json_atomic

SCOPE = "fixture/video"


def clip(index: int, vectors: np.ndarray, *, cameras: tuple[str, ...] = ("cam0",)) -> ClipDescriptors:
    data = np.broadcast_to(vectors[:, None, None, :], (len(vectors), len(cameras), 1, vectors.shape[-1])).copy()
    return ClipDescriptors(f"video/clip_{index:03d}", index * 4.0, ClipAppearance(
        np.arange(7, 7 + len(vectors), dtype=np.int32), cameras, CLIP_CACHED, "b" * 64,
        data, np.ones(data.shape[:-1], bool), np.full(len(vectors), 0.8),
    ))


def test_swapped_assignment_uses_global_margin_and_excludes_duplicate_ids() -> None:
    scores = np.array([[0.91, 0.89], [0.93, 0.72]])
    ids = np.array([44, 91], np.int32)
    config = PlayerIdentityLinkingConfig()
    swap = _assign(scores, ids, ("a", "b"), config)
    row = _assign(scores, ids, ("a", "b"), replace(config, margin_mode="row_margin"))

    assert [(link.track_id, link.global_player_id) for link in swap] == [(44, "b"), (91, "a")]
    # Drop of 1.82 against the best alternative 1.63 (reuse a and a dummy).
    assert swap[0].margin == pytest.approx(0.19)
    assert row[0].reason == "below_min_margin" and row[0].global_player_id is None
    assert row[1].global_player_id == "a"


def test_causal_updates_in_time_order_stop_at_eight_and_keep_ids_across_track_swaps() -> None:
    first = clip(0, np.eye(2))
    later = [clip(i, np.eye(2)[::-1]) for i in range(1, 12)]
    result = link_players([*later[::-1], first], PlayerIdentityLinkingConfig(), identity_scope=SCOPE)
    assert list(result.links) == [first.clip_id, *(part.clip_id for part in later)]
    assert [item.global_player_id for item in result.links[later[0].clip_id]] == ["player_02", "player_01"]
    assert [update.clip_id for update in result.updates] == [part.clip_id for part in later[:7] for _ in range(2)]
    assert [len(player["cam0"]) for player in result.gallery.samples] == [8, 8]


def test_open_set_distinguishes_score_and_margin_failures() -> None:
    anchor = clip(0, np.array([[1., 0., 0.], [0., 1., 0.]]))
    unknown = clip(1, np.array([[0.8, 0., 0.6], [0., 0.845, np.sqrt(1 - 0.845**2)]]))
    result = link_players([anchor, unknown], PlayerIdentityLinkingConfig.preset("open_set_safe"), identity_scope=SCOPE)
    assert [item.reason for item in result.links[unknown.clip_id]] == ["below_min_score", "below_min_margin"]
    assert [item.status for item in result.links[unknown.clip_id]] == ["unresolved", "unresolved"]


def test_no_common_camera_stays_unresolved() -> None:
    first = clip(0, np.eye(2))
    later = clip(1, np.eye(2), cameras=("cam9",))
    result = link_players([first, later], PlayerIdentityLinkingConfig(), identity_scope=SCOPE)
    assert {item.reason for item in result.links[later.clip_id]} == {"no_common_appearance"}


def test_window_clustering_tracks_with_per_clip_exclusion_and_guards_large_windows() -> None:
    config = PlayerIdentityLinkingConfig(update_mode=FIXED, scope_mode=WINDOW_CLUSTERING)
    parts = [clip(i, np.eye(2)[::(-1 if i % 2 else 1)]) for i in range(7)]
    result = link_players(parts, config, identity_scope=SCOPE)
    assert [item.global_player_id for item in result.links[parts[-2].clip_id]] == ["player_02", "player_01"]
    with pytest.raises(ValueError, match=r"42 nodes; at most 32"):
        link_players([clip(i, np.eye(6)) for i in range(7)], config, identity_scope=SCOPE)

    moderate_match = clip(1, np.array([[0.8, 0.6], [-0.6, 0.8]]))
    independent = link_players([parts[0], moderate_match], PlayerIdentityLinkingConfig(), identity_scope=SCOPE)
    assert all(link.status == "accepted" for link in independent.links[moderate_match.clip_id])
    window = link_players([parts[0], moderate_match], config, identity_scope=SCOPE)
    assert {link.reason for link in window.links[moderate_match.clip_id]} == {"no_anchored_cluster"}


def test_window_clustering_uses_dev_calibrated_center() -> None:
    anchor = clip(0, np.array([[1.0, 0.0]]))
    query = clip(1, np.array([[0.83, np.sqrt(1 - 0.83**2)]]))
    config = PlayerIdentityLinkingConfig(update_mode=FIXED, scope_mode=WINDOW_CLUSTERING)
    result = link_players([anchor, query], config, identity_scope=SCOPE)
    matched, = result.links[query.clip_id]
    assert matched.global_player_id == "player_01"
    assert matched.score == pytest.approx(0.56177222)


def test_later_window_resolves_an_overlapping_row_and_keeps_an_accepted_row() -> None:
    def pair(degrees: float) -> np.ndarray:
        angle = radians(degrees)
        vectors: np.ndarray = np.array([[cos(angle), sin(angle), 0.0], [0.0, 0.0, 1.0]])
        return vectors

    anchor = clip(0, pair(0))
    overlap = clip(6, pair(37))
    first_window = [anchor, *(clip(i, pair(180)) for i in range(1, 6)), overlap]
    config = PlayerIdentityLinkingConfig(update_mode=FIXED, scope_mode=WINDOW_CLUSTERING)
    before = link_players(first_window, config, identity_scope=SCOPE).links[overlap.clip_id]
    assert [link.global_player_id for link in before] == [None, "player_02"]

    after = link_players([*first_window, clip(7, pair(17))], config, identity_scope=SCOPE).links[overlap.clip_id]
    assert after[0].global_player_id == "player_01"
    assert after[1] == before[1]


def test_explicit_anchor_and_pinned_external_gallery_preserve_registry_ids(tmp_path: Path) -> None:
    first, later = clip(0, np.eye(2)), clip(1, np.eye(2)[::-1])
    config = PlayerIdentityLinkingConfig(init_mode=EXPLICIT_CLIP, clip_id=later.clip_id)
    original = link_players([first, later], config, identity_scope=SCOPE)
    assert original.anchor_clip_id == later.clip_id
    assert [option.global_player_id for option in original.links[first.clip_id]] == ["player_02", "player_01"]
    path = tmp_path / "identity_gallery.json"
    write_json_atomic(path, IdentityGallery.from_anchor(SCOPE, later.appearance).document())
    digest = dual_sha256(path)
    external = load_identity_gallery(path, digest, identity_scope=SCOPE, encoder=CLIP_CACHED)
    external_config = PlayerIdentityLinkingConfig(init_mode=EXTERNAL_REGISTRY, external_registry=path,
                                                 external_registry_sha256=digest)
    resumed = link_players([first], external_config, identity_scope=SCOPE, external=external)
    assert resumed.anchor_clip_id is None and resumed.links[first.clip_id] == original.links[first.clip_id]
    assert len(external.samples[0]["cam0"]) == 1  # This run can be repeated with the same loaded registry.
    with pytest.raises(ValueError, match="different video scope"):
        load_identity_gallery(path, digest, identity_scope="fixture/other", encoder=CLIP_CACHED)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_identity_gallery(path, "0" * 64, identity_scope=SCOPE, encoder=CLIP_CACHED)


def test_tracking_bound_sidecars_preserve_standard_readers(tmp_path: Path) -> None:
    first = clip(0, np.eye(2))
    config = PlayerIdentityLinkingConfig.preset("match_default")
    result = link_players([first], config, identity_scope=SCOPE)
    digests = write_identity_outputs(
        tmp_path, result, config, base_manifest_sha256="a" * 64,
        tracking_sha256="b" * 64, identity_inputs_sha256="c" * 64,
    )
    assert digests.open(tmp_path).per_clip[first.clip_id][0]["player_track_id"] == 7
    for name, digest in (
        (REGISTRY_FILE, digests.registry_sha256), (LINKS_FILE, digests.links_sha256),
        (GALLERY_FILE, digests.gallery_sha256),
    ):
        doc = read_pinned_json(tmp_path / name, digest)
        assert doc["source"] == "auto_link"
        assert doc["tracking_sha256"] == "b" * 64
        assert doc["identity_inputs_sha256"] == "c" * 64
    gallery = load_identity_gallery(
        tmp_path / GALLERY_FILE, digests.gallery_sha256, identity_scope=SCOPE, encoder=CLIP_CACHED,
    )
    assert gallery.registry_ids == ("player_01", "player_02")

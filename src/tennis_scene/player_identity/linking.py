"""Deterministic player identity linking over chronological clip descriptors."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from src.tasks.player_association.appearance.parts import NativeParts, part_distance
from src.tennis_scene.player_identity.descriptors import ClipAppearance
from src.tennis_scene.player_identity.gallery import IdentityGallery, Prototype
from src.tennis_scene.player_identity.linking_config import (
    AUTO_WARMUP,
    CAUSAL,
    CLIP_CACHED,
    EXPLICIT_CLIP,
    EXTERNAL_REGISTRY,
    MAX_WINDOW_NODES,
    WARMUP_CLIPS,
    WINDOW_CLUSTERING,
    PlayerIdentityLinkingConfig,
)

_UPDATE_MIN_SCORE = 0.72
_UPDATE_MIN_MARGIN = 0.08
_UPDATE_MIN_QUALITY = 0.35
_WINDOW_CLIPS = 6
_WINDOW_STRIDE = 5
# #2746 Axis G, fitted on dev same-node vs different-node pairs.
_EDGE_CENTER = 0.8566
_EDGE_SLOPE = 41.9233


@dataclass(frozen=True)
class ClipDescriptors:
    clip_id: str
    start_sec: float
    appearance: ClipAppearance


@dataclass(frozen=True)
class PlayerLink:
    track_id: int
    global_player_id: str | None
    score: float
    margin: float
    reason: str

    @property
    def status(self) -> str:
        return "unresolved" if self.global_player_id is None else "accepted"


@dataclass(frozen=True)
class GalleryUpdate:
    clip_id: str
    track_id: int
    global_player_id: str
    cameras: tuple[str, ...]


@dataclass(frozen=True)
class LinkingResult:
    links: dict[str, tuple[PlayerLink, ...]]
    gallery: IdentityGallery
    anchor_clip_id: str | None
    updates: tuple[GalleryUpdate, ...]


def _by_camera(appearance: ClipAppearance) -> dict[str, Prototype]:
    return {c: (appearance.embeddings[:, v], appearance.visible[:, v]) for v, c in enumerate(appearance.camera_ids)}


def _score_matrix(left: Mapping[str, Prototype], right: Mapping[str, Prototype], shape: tuple[int, int],
                  encoder: str) -> NDArray[np.float64]:
    total: NDArray[np.float64] = np.zeros(shape, np.float64)
    counts: NDArray[np.int32] = np.zeros(shape, np.int32)
    for camera in sorted(left.keys() & right.keys()):
        x, x_vis = left[camera]
        y, y_vis = right[camera]
        if encoder == CLIP_CACHED:
            score = x[:, 0] @ y[:, 0].T
            valid = x_vis[:, 0, None] & y_vis[None, :, 0]
        else:
            distances, valid = part_distance(NativeParts(x.astype(np.float32), x_vis), NativeParts(y.astype(np.float32), y_vis))
            score = 1.0 - distances
        total += np.where(valid, np.clip(score, -1.0, 1.0), 0.0)
        counts += valid
    return np.divide(total, counts, out=np.full(shape, np.nan), where=counts > 0)


def _assign(scores: NDArray[np.float64], track_ids: NDArray[np.int32], registry: tuple[str, ...],
            config: PlayerIdentityLinkingConfig) -> tuple[PlayerLink, ...]:
    """Solve with a dedicated dummy of value min_score for each row, then gate margins."""
    players, registered = scores.shape
    cost = np.full((players, registered + players), np.inf, np.float64)
    cost[:, :registered] = np.where(np.isfinite(scores), -scores, np.inf)
    rows = np.arange(players)
    cost[rows, rows + registered] = -config.min_score
    _, columns = linear_sum_assignment(cost)
    optimum = float(cost[rows, columns].sum())

    links = []
    for row, (column, local_id) in enumerate(zip(columns, track_ids, strict=True)):
        track_id = int(local_id)
        finite = scores[row, np.isfinite(scores[row])]
        if not len(finite):
            links.append(PlayerLink(track_id, None, 0.0, 0.0, "no_common_appearance"))
            continue
        if column >= registered:
            best = float(finite.max())
            reason = "below_min_score" if best < config.min_score else "one_to_one_conflict"
            links.append(PlayerLink(track_id, None, best, 0.0, reason))
            continue
        score = float(scores[row, column])
        if config.margin_mode == "swap_margin":
            alternative = cost.copy()
            alternative[row, column] = np.inf
            other_rows, other_columns = linear_sum_assignment(alternative)
            margin = max(0.0, float(alternative[other_rows, other_columns].sum()) - optimum)
        else:
            others = scores[row, np.arange(registered) != column]
            runner_up = float(np.max(others[np.isfinite(others)], initial=-1.0))
            margin = score - runner_up
        # In the square assignment a strictly worse match than its own dummy is impossible.
        if margin < config.min_margin:
            links.append(PlayerLink(track_id, None, score, 0.0, "below_min_margin"))
        else:
            links.append(PlayerLink(track_id, registry[column], score, margin, "matched"))
    return tuple(links)


def _warmup(clips: Sequence[ClipDescriptors]) -> ClipDescriptors:
    eligible = [clip for clip in clips[:WARMUP_CLIPS] if clip.appearance.visible.any(axis=(1, 2)).all()]
    if not eligible:
        raise ValueError("No warm-up clip among the first five has appearance for every player")

    def score(clip: ClipDescriptors) -> tuple[bool, float]:
        appearance = clip.appearance
        return bool(appearance.visible.any(axis=-1).all()), float((appearance.quality.mean() + appearance.quality.min()) / 2)

    return max(eligible, key=score)


def _greedy_clusters(scores: NDArray[np.float64], views: list[int]) -> list[set[int]]:
    """Merge positive-evidence groups in descending edge order with clip exclusion."""
    clusters = [{i} for i in range(len(views))]
    cluster_views = [{view} for view in views]
    owner = list(range(len(views)))
    edges = sorted(
        ((scores[i, j], i, j) for i, j in combinations(range(len(views)), 2) if scores[i, j] > 0),
        reverse=True,
    )
    for _, i, j in edges:
        a, b = owner[i], owner[j]
        if cluster_views[a] & cluster_views[b]:
            continue
        if sum(scores[x, y] for x in sorted(clusters[a]) for y in sorted(clusters[b])) > 0:
            for member in clusters[b]:
                owner[member] = a
            clusters[a].update(clusters[b])
            cluster_views[a].update(cluster_views[b])
            clusters[b].clear()
    return [cluster for cluster in clusters if cluster]


def _window_links(clips: Sequence[ClipDescriptors], gallery: IdentityGallery,
                  config: PlayerIdentityLinkingConfig) -> dict[str, tuple[PlayerLink, ...]]:
    result: dict[str, tuple[PlayerLink, ...]] = {}
    anchors = gallery.prototypes()
    registered = len(gallery.registry_ids)
    for start in range(0, len(clips), _WINDOW_STRIDE):
        window = clips[start:start + _WINDOW_CLIPS]
        groups = [anchors, *(_by_camera(clip.appearance) for clip in window)]
        sizes = [registered, *(len(clip.appearance.track_ids) for clip in window)]
        count = sum(sizes)
        if count > MAX_WINDOW_NODES:
            raise ValueError(f"Window at {window[0].clip_id} has {count} nodes; at most {MAX_WINDOW_NODES} are supported")
        views: list[int] = np.repeat(np.arange(len(groups)), sizes).tolist()
        cameras = sorted({camera for group in groups for camera in group})
        joined = {
            camera: (np.concatenate([group[camera][0] if camera in group else np.zeros((n, *gallery.shape))
                                     for n, group in zip(sizes, groups, strict=True)]),
                     np.concatenate([group[camera][1] if camera in group else np.zeros((n, gallery.shape[0]), bool)
                                     for n, group in zip(sizes, groups, strict=True)]))
            for camera in cameras
        }
        scores = _score_matrix(joined, joined, (count, count), gallery.encoder)
        edges = np.where(np.isfinite(scores), np.clip((scores - _EDGE_CENTER) * _EDGE_SLOPE, -8.0, 8.0), 0.0)
        view_axis = np.asarray(views)
        edges[view_axis[:, None] == view_axis] = 0.0
        clusters = _greedy_clusters(edges, views)
        anchored = {min(c): sorted(c) for c in clusters if min(c) < registered}
        owner = {node: slot for slot, cluster in anchored.items() for node in cluster}
        offset = registered
        for clip, size in zip(window, sizes[1:], strict=True):
            if clip.clip_id not in result:
                # Score each anchored cluster with its support from other clips only.
                choices = np.full((size, registered), np.nan)
                for anchor, cluster in anchored.items():
                    peers = [j for j in cluster if not offset <= j < offset + size]
                    for p, sample in enumerate(scores[offset:offset + size, peers]):
                        finite = sample[np.isfinite(sample)]
                        if len(finite):
                            choices[p, anchor] = finite.mean()
                decisions = _assign(choices, clip.appearance.track_ids, gallery.registry_ids, config)
                guarded = []
                for p, link in enumerate(decisions):
                    slot = owner.get(offset + p)
                    if slot is None:
                        link = PlayerLink(link.track_id, None, link.score, 0.0, "no_anchored_cluster")
                    elif link.global_player_id is not None and link.global_player_id != gallery.registry_ids[slot]:
                        link = PlayerLink(link.track_id, None, link.score, 0.0, "cluster_assignment_disagreement")
                    guarded.append(link)
                result[clip.clip_id] = tuple(guarded)
            offset += size
        if start + _WINDOW_CLIPS >= len(clips):
            break
    return result


def link_players(clips: Sequence[ClipDescriptors], config: PlayerIdentityLinkingConfig, *, identity_scope: str,
                 external: IdentityGallery | None = None) -> LinkingResult:
    """Link all P rows, retaining input-only enrollment and causal query updates."""
    if (not clips or not identity_scope.strip() or len({clip.clip_id for clip in clips}) != len(clips)
            or any(not clip.clip_id or not math.isfinite(clip.start_sec) or clip.start_sec < 0 for clip in clips)):
        raise ValueError("Linking requires a video scope and unique clips on a finite, nonnegative timeline")
    ordered = sorted(clips, key=lambda clip: (clip.start_sec, clip.clip_id))
    if any(clip.appearance.encoder != config.encoder for clip in ordered):
        raise ValueError("Planned linking encoder does not match the stored descriptors")
    anchor = None
    links = {}
    if config.init_mode == EXTERNAL_REGISTRY:
        if external is None or (external.identity_scope, external.encoder) != (identity_scope, config.encoder):
            raise ValueError("Missing external gallery for this identity scope and encoder")
        # Keep repeated runs independent even when the caller reuses a loaded gallery.
        gallery = IdentityGallery(external.identity_scope, external.registry_version, external.registry_ids,
                                  external.encoder, external.feature_identity, external.shape,
                                  [{camera: list(rows) for camera, rows in player.items()} for player in external.samples])
    else:
        if external is not None:
            raise ValueError("External gallery requires gallery.init_mode=external_registry")
        if config.init_mode == AUTO_WARMUP:
            anchor = _warmup(ordered)
        elif config.init_mode == EXPLICIT_CLIP:
            anchor = next((clip for clip in ordered if clip.clip_id == config.clip_id), None)
        if anchor is None:
            raise ValueError(f"Explicit anchor clip is outside the video batch: {config.clip_id}")
        gallery = IdentityGallery.from_anchor(identity_scope, anchor.appearance)
        links[anchor.clip_id] = tuple(PlayerLink(int(t), gid, 1.0, 0.0, "gallery_anchor")
                                      for t, gid in zip(anchor.appearance.track_ids, gallery.registry_ids, strict=True))
    for clip in ordered:
        gallery.check_appearance(clip.appearance)

    queries = [clip for clip in ordered if clip is not anchor]
    updates = []
    if config.scope_mode == WINDOW_CLUSTERING:
        links.update(_window_links(queries, gallery, config))
    else:
        prototypes = gallery.prototypes()
        slots = {gid: i for i, gid in enumerate(gallery.registry_ids)}
        for clip in queries:
            appearance = clip.appearance
            scores = _score_matrix(_by_camera(appearance), prototypes, (len(appearance.track_ids), len(slots)), config.encoder)
            decisions = _assign(scores, appearance.track_ids, gallery.registry_ids, config)
            links[clip.clip_id] = decisions
            if config.update_mode != CAUSAL:
                continue
            for p, decision in enumerate(decisions):
                gid = decision.global_player_id
                if (gid is not None and decision.score >= _UPDATE_MIN_SCORE and decision.margin >= _UPDATE_MIN_MARGIN
                        and appearance.quality[p] >= _UPDATE_MIN_QUALITY):
                    added = gallery.add(slots[gid], appearance, p)
                    if added:
                        updates.append(GalleryUpdate(clip.clip_id, decision.track_id, gid, added))
            if updates and updates[-1].clip_id == clip.clip_id:
                prototypes = gallery.prototypes()
    return LinkingResult({clip.clip_id: links[clip.clip_id] for clip in ordered}, gallery,
                         None if anchor is None else anchor.clip_id, tuple(updates))

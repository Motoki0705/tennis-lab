"""Rebuild C16 wrists-auto evidence on the shared edited contact and ball inputs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np

from src.tennis_scene.analytics.player_observations.candidates import (
    build_observations_from_windows,
)
from src.tennis_scene.analytics.player_observations.inputs import (
    FrozenInputs,
    FrozenWindow,
    IdentityInput,
)
from src.tennis_scene.analytics.point_outcome.inputs import digest_json
from src.tennis_scene.analytics.point_outcome.sequence.meiji import (
    V6_MANIFEST,
    MeijiObservations,
)
from src.tennis_scene.analytics.point_outcome.sequence.player_evidence import (
    PlayerEvidence,
    project_player_evidence,
)
from src.tennis_scene.analytics.point_outcome.sequence.projection import PLAYER_PINS
from src.utils.inference_benchmark_inputs import read_pinned_json
from src.utils.tennis_scoring import CourtEnd


@dataclass(frozen=True, slots=True)
class PlayerWindows:
    identity: IdentityInput
    windows: tuple[FrozenWindow, ...]
    opening_a_end: CourtEnd
    fixed_document_sha256: str


def _copy_window_arrays(window: FrozenWindow) -> FrozenWindow:
    scene = window.scene
    ids = scene.players.track_ids
    # The pose reader already materializes the combined landmarks and validity.
    # Copy the remaining file-backed columns before retaining this window.
    return replace(
        window,
        scene=replace(
            scene,
            ball=np.array(scene.ball, copy=True),
            ball_valid=np.array(scene.ball_valid, copy=True),
            players=replace(
                scene.players,
                track_ids=None if ids is None else np.array(ids, copy=True),
            ),
        ),
        placed=None if window.placed is None else np.array(window.placed, copy=True),
    )


def load_player_windows(
    meiji: Path, fixed_players: Path, original: MeijiObservations
) -> PlayerWindows:
    root = meiji / "benchmarks/multiview-v6"
    manifest = read_pinned_json(root / "manifest.json", V6_MANIFEST)
    fixed = read_pinned_json(fixed_players, PLAYER_PINS["match_default"])
    inputs = FrozenInputs(root, manifest, original.release)
    identity = inputs.identity(
        "match_default", auto_binding_sha256=fixed["input_sha256"]["auto_binding"]
    )
    opening_a_end = fixed["settings"]["opening_a_end"]
    if type(opening_a_end) is not int or opening_a_end not in (-1, 1):
        raise ValueError("C16 opening label convention must identify a court end")
    windows = tuple(_copy_window_arrays(window) for window in inputs.windows(identity))
    return PlayerWindows(
        identity, windows, cast(CourtEnd, opening_a_end), digest_json(fixed)
    )


def project_windows(
    base: PlayerWindows, observed: MeijiObservations
) -> tuple[PlayerEvidence, str]:
    release = observed.release
    labels = {row.clip_id: row for row in release.clips}
    by_clip = {clip.clip_id: clip for clip in observed.match.clips}
    if labels.keys() != by_clip.keys() or labels.keys() != {
        row.timeline.clip_id for row in base.windows
    }:
        raise ValueError("C16 windows and edited clips have different inventories")
    windows = []
    for window in base.windows:
        key = window.timeline.clip_id
        track = by_clip[key].track
        windows.append(
            replace(
                window,
                timeline=labels[key],
                scene=replace(
                    window.scene, ball=track.positions, ball_valid=track.valid
                ),
            )
        )
    document = build_observations_from_windows(
        release, base.identity, windows, opening_a_end=base.opening_a_end
    )
    digest = digest_json(document)
    evidence = project_player_evidence(
        document,
        observed.match,
        dataset=release.dataset_id,
        video=release.video_id,
        manifest=release.manifest_sha256,
        sums=release.sha256sums_sha256,
        condition="match_default",
    )
    return evidence, digest

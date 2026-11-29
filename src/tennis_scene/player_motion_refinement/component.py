"""The offline component shared by the comparison and future scene integrations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.player_motion_refinement.contracts import (
    MotionProvenance,
    Origin,
    RawEvidence,
    RefinedPlayerMotion,
    RefinementConfig,
)
from src.tennis_scene.player_motion_refinement.geometry import MeshGeometry, geometry_at
from src.tennis_scene.player_motion_refinement.heading import (
    forward_angle,
    render_parameters,
)
from src.tennis_scene.player_motion_refinement.refine import (
    MotionSupport,
    SavedState,
    refine_state,
)


@dataclass(frozen=True)
class RefinementInputs:
    player_ids: NDArray[np.int64]
    saved: SavedState
    support: MotionSupport
    raw: RawEvidence
    betas: NDArray[np.float32]
    saved_vertices: NDArray[np.float32]
    provenance: MotionProvenance


def refine_player_motion(
    inputs: RefinementInputs,
    geometry: MeshGeometry,
    config: RefinementConfig,
) -> RefinedPlayerMotion:
    if geometry.identity != inputs.provenance.body_model:
        raise ValueError("Refinement model does not match the pinned body geometry")
    state = refine_state(inputs.saved, inputs.support, config)
    mesh_valid = state.mesh_valid
    generated = (state.pose.origin == Origin.interpolated) & mesh_valid
    changed_vertices = generated.any() or not np.array_equal(
        mesh_valid, inputs.raw.mesh_valid
    )
    vertices = (
        inputs.saved_vertices.copy() if changed_vertices else inputs.saved_vertices
    )
    if changed_vertices:
        vertices[~mesh_valid] = 0
    joints = np.zeros((*mesh_valid.shape, 17, 3), np.float32)
    players, frames = np.nonzero(mesh_valid)
    for offset in range(0, len(players), 32):
        section = slice(offset, offset + 32)
        p, f = players[section], frames[section]
        local, joints[p, f] = geometry_at(
            state,
            inputs.saved_vertices,
            inputs.betas,
            inputs.support.scale,
            geometry,
            p,
            f,
        )
        if changed_vertices:
            modified = generated[p, f]
            vertices[p[modified], f[modified]] = local[modified]

    head = state.heading.valid
    forward = np.full(head.shape, np.nan, np.float64)
    yaw = np.zeros(head.shape, np.float32)
    orient = np.zeros((*head.shape, 3), np.float32)
    if head.any():
        forward[head] = forward_angle(state.rotation[head])
        yaw[head], orient[head] = render_parameters(state.rotation[head])
    return RefinedPlayerMotion(
        inputs.support.timeline,
        inputs.player_ids,
        inputs.support.tracks,
        inputs.raw,
        state,
        inputs.betas,
        inputs.support.scale,
        forward,
        yaw,
        orient,
        vertices,
        joints,
        config,
        inputs.provenance,
    )

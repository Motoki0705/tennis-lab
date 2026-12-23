"""Renderers of the components that only a match store holds."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

from src.tennis_scene.ball_positions import STATES
from src.tennis_scene.multiview_pose.schema import RowRejection
from src.tennis_scene.visualization.review.rendering import (
    COLORS_MPL,
    RenderResult,
    as_array,
    count_true,
    court_axes,
    renders,
    save_plot,
)

if TYPE_CHECKING:
    from src.tennis_scene.visualization.review.gallery import Review

_OTHERS = "#b4bfc4"


@renders("external_ball_positions", "match_ball_positions", 1)
def render_ball_positions(review: Review, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
    """Show in which frames each camera has an annotated position, and of what kind."""
    states = as_array(value["status"])
    present: np.ndarray = as_array(value["position_present"]).astype(bool)
    names = [str(name) for name in value["camera_ids"]]

    def plot(ax: Any) -> None:
        for order, code in enumerate(np.unique(states[present])):
            rows, frames = np.nonzero(present & (states == code))
            ax.scatter(frames, rows, s=26, marker="|", color=f"C{order}", label=STATES[int(code)])
        ax.set(xlabel="source frame", xlim=(-.5, states.shape[1] - .5), ylim=(len(names) - .5, -1.5),  # room for the legend
               title="Annotated ball positions — blank: no position")
        ax.set_yticks(np.arange(len(names)), names)
        if present.any():
            ax.legend(loc="upper right", ncol=2)

    image = save_plot(review.output / "images" / f"{node}_timeline.png", plot, figsize=(10, 3.5))
    details = []
    for row, name in enumerate(names):
        kinds = Counter(STATES[int(code)] for code in states[row][present[row]])
        parts = [f"{kind} {count}" for kind, count in kinds.items()]
        details.append((name, ", ".join([*parts, f"no position {count_true(~present[row])}"])))
    return [image], details


@renders("multiview_pose", "frame_pose_candidates", 1)
def render_pose_candidates(review: Review, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
    """Show the 3D people found independently in each frame, before they are tracked."""
    counts = np.diff(as_array(value["frame_offsets"]))
    positions = as_array(value["positions_m"])
    valid: np.ndarray = as_array(value["joint_valid"]).astype(bool)
    ambiguous: np.ndarray = as_array(value["ambiguous"]).astype(bool)
    joints = valid.sum(1)
    centres = np.divide((positions[..., :2] * valid[..., None]).sum(1), joints[:, None],
                        out=np.full((len(positions), 2), np.nan), where=joints[:, None] > 0)

    def topdown(ax: Any) -> None:
        court_axes(ax)
        ax.scatter(*centres[~ambiguous].T, s=4, alpha=.4, color=COLORS_MPL[3], label="candidate")
        ax.scatter(*centres[ambiguous].T, s=10, color=COLORS_MPL[0], label="ambiguous assignment")
        ax.set_title("3D person candidates of all frames")
        ax.legend()

    def timeline(ax: Any) -> None:
        ax.plot(counts, lw=1, color=COLORS_MPL[1])
        ax.set(xlabel="source frame", ylabel="3D candidates", ylim=(-.1, max(4, int(counts.max())) + 1),
               title="3D person candidates per frame")
        ax.grid(alpha=.2)

    images = [save_plot(review.output / "images" / f"{node}_topdown.png", topdown, figsize=(7, 8)),
              save_plot(review.output / "images" / f"{node}_timeline.png", timeline)]
    details = [("candidates", f"{len(positions)} in {count_true(counts)}/{len(counts)} frames"),
               ("valid joints", str(count_true(valid))), ("ambiguous candidates", str(count_true(ambiguous)))]
    for name, codes in zip(value["camera_ids"], value["row_rejection_codes"], strict=True):
        reasons = Counter(RowRejection(int(code)).name.lower() for code in as_array(codes))
        details.append((f"{name} detections", ", ".join(f"{reason} {count}" for reason, count in reasons.most_common()) or "none"))
    return images, details


@renders("multiview_tracking", "multiview_pose_tracks", 1)
def render_pose_tracks(review: Review, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
    """Show every 3D track, and which of them were selected as the players."""
    offsets = as_array(value["frame_offsets"])
    frames: np.ndarray = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    tracks, torso = as_array(value["track_ids"]), as_array(value["torso_m"])
    observed = as_array(value["candidate_indices"]) >= 0
    decisions = value["selection"]["decisions"]
    players = [track for track, item in enumerate(decisions) if item["reason"] == "selected"]

    def plot(ax: Any) -> None:
        court_axes(ax)
        for track in sorted(range(len(decisions)), key=lambda item: item in players):
            path: np.ndarray = np.full((len(offsets) - 1, 2), np.nan)  # an absent frame breaks the line
            path[frames[tracks == track]] = torso[tracks == track, :2]
            selected = track in players
            ax.plot(path[:, 0], path[:, 1], lw=1.4 if selected else .8, marker=".", markersize=2,
                    color=COLORS_MPL[players.index(track) % len(COLORS_MPL)] if selected else _OTHERS,
                    label=f"track {track}" if selected else None)
        ax.set_title("3D person tracks — grey: not selected as a player")
        if players:
            ax.legend()

    image = save_plot(review.output / "images" / f"{node}_topdown.png", plot, figsize=(7, 8))
    details = [("tracks", f"{len(decisions)}, of which {len(players)} selected as players")]
    for track in players:
        rows = tracks == track
        details.append((f"track {track}", f"side {decisions[track]['side']:+d}; {count_true(rows & observed)} observed frames, "
                                          f"{count_true(rows & ~observed)} predicted; {decisions[track]['court_frames']} on court"))
    others = Counter(item["reason"] for item in decisions if item["reason"] != "selected")
    details.extend((f"not selected: {reason}", f"{count} tracks") for reason, count in others.most_common())
    return [image], details


@renders("multiview_scene_inputs", "multiview_scene_inputs", 1)
def render_scene_inputs(review: Review, node: str, camera: str, value: dict[str, Any]) -> RenderResult:
    """Show the 3D joints that were fixed for each player before the body was fitted."""
    people, pins = value["people"], value["pins"]
    joints = as_array(people["skeleton"]["valid"]).sum(-1)
    identities = as_array(people["grouped"]["identities"]).tolist()
    cameras = as_array(people["grouped"]["visibility"]).any(-1).sum(1)

    def plot(ax: Any) -> None:
        shown = ax.imshow(joints, aspect="auto", interpolation="nearest", cmap="viridis", vmin=0, vmax=17,
                          extent=(-.5, joints.shape[1] - .5, len(joints) - .5, -.5))
        ax.figure.colorbar(shown, ax=ax, label="valid 3D joints")
        ax.set(xlabel="source frame", title="Fixed 3D joints per player")
        ax.set_yticks(np.arange(len(identities)), [f"player {identity}" for identity in identities])

    images = [save_plot(review.output / "images" / f"{node}_joints.png", plot, figsize=(10, 3.5))] if identities else []
    details = [("recipe", str(pins["recipe"]))]
    for row, identity in enumerate(identities):
        details.append((f"player {identity}", (
            f"side {people['sides'][row]:+d}; {count_true(joints[row])}/{joints.shape[1]} frames with 3D joints; "
            f"seen by {cameras[row].mean():.1f} cameras on average; "
            f"{count_true(people['interpolated_joints'][row])} interpolated joints; "
            f"{count_true(people['id_ambiguous'][row])} frames of uncertain identity"
        )))
    return images, details

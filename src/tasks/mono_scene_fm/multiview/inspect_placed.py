"""The clips of a match after the rules of this package, in the form of ``inspection``.

``inspect_match`` shows what the standard pipeline saved. Here the players, the bodies
and the ball come from ``match_players`` and ``match_ball``. The videos lie off the
cameras of these versions by the motion of the cameras, and by a lens that bends. The
3D is drawn where the pictures show it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, partial
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.tennis_scene.analytics.ingest.input_files import (
    FileRef,
    file_sha256,
    json_object,
)

from ..features.inputs import Row
from .inspect_match import from_serves, marks, seats
from .inspect_meiji3 import arrays
from .inspection import Clip
from .match_cameras import Motion
from .match_clips import MatchClip, MatchClips
from .players import load_tracked
from .teacher import verified

# The triangulation weighs a view by the scale of the player in it. A joint then lies
# further off in the view that counts least, without being wrong.
HEIGHT_SHARE = 0.15
# The axis of the players in the arrays of ``players`` that are shown.
PLAYER_AXIS = dict(
    rows=0,
    joints=0,
    joint_valid=0,
    inliers=0,
    reprojection_px=0,
    exchanged=0,
    undecided=0,
    filled=0,
    uv=2,
    confidence=2,
    observed=2,
)
BODY = (
    "position",
    "position_valid",
    "yaw",
    "global_orient",
    "body_pose",
    "betas",
    "scale",
    "valid",
)


@dataclass(frozen=True)
class PlacedMatch:
    clips: MatchClips
    players: Path
    bodies: Path  # from the stage placed
    balls: Path

    def __post_init__(self) -> None:
        for stage in (self.players, self.balls):
            self.clips.same(stage)
        manifest = json_object((self.bodies / "manifest.json").read_bytes(), "bodies")
        if manifest["players_sha256"] != file_sha256(self.players / "manifest.json"):
            raise ValueError(f"{self.bodies}: placed on another version of the players")

    @cached_property
    def rows(self) -> dict[str, Row]:
        manifest = json_object((self.players / "manifest.json").read_bytes(), "players")
        return {row["clip"]: row for row in manifest["clips"]}

    @property
    def names(self) -> list[str]:
        return list(self.rows)

    @property
    def label(self) -> str:
        digest: str = file_sha256(self.bodies / "manifest.json")
        return f"{self.clips.match_id}-{digest[:8]}"

    @cached_property
    def files(self) -> dict[str, dict[str, FileRef]]:
        return {
            stage: dict(verified(path)[0])
            for stage, path in (("bodies", self.bodies), ("balls", self.balls))
        }

    @cached_property
    def usual(self) -> NDArray[np.float64]:
        """[view, 2] how far the middle of the picture lies off for most of the match."""
        found = [
            middle_off(self.clips.motion(name, row["frames"]))
            for name, row in self.rows.items()
        ]
        result: NDArray[np.float64] = np.median(np.concatenate(found, 1), 1)
        return result

    def read(self, name: str) -> Clip:
        self.clips.verify([name])
        clip, players = self.clips.read(name), load_tracked(self.players, name)
        if (players["joint_valid"].any(-1) & players["undecided"]).any():
            raise ValueError(
                f"{name}: 3D joints at times without a decided left and right"
            )
        sides = [-1] * clip.per_side[0] + [1] * clip.per_side[1]
        order, who = seats(
            sides,
            players["joints"][..., 0],
            players["joint_valid"],
            float(clip.views.cameras[0].center[1]),
        )
        bodies = arrays(self.files["bodies"][name])
        detected, guessed = self.clips.annotated(name)
        events = self.clips.events(name)
        off = np.linalg.norm(middle_off(clip.motion) - self.usual[:, None], axis=2)
        return Clip(
            name,
            self.clips.split_of(name),
            who,
            clip.views.cameras,
            clip.pictures.source,
            (clip.pictures,),
            {k: players[k].take(order, axis) for k, axis in PLAYER_AXIS.items()},
            arrays(self.files["balls"][name]),
            detected,
            guessed,
            marks(events),
            from_serves(name, events),
            "serve",
            {key: bodies[key][order] for key in BODY},
            None,
            [(np.arange(len(px), dtype=np.int64), px) for px in off],
            partial(filmed, clip),
            HEIGHT_SHARE,
        )


def middle_off(motion: Motion) -> NDArray[np.float64]:
    """[view, own frame, 2] picture minus calibration in the middle of the picture."""
    views, frames = motion.shift.shape[:2]
    view, frame = np.indices((views, frames)).reshape(2, -1)
    middle = np.stack([c.intrinsic[:2, 2] for c in motion.cameras])[view]
    result: NDArray[np.float64] = motion.off(view, frame, middle)
    return result.reshape(views, frames, 2)


def filmed(
    clip: MatchClip, v: int, frames: NDArray[np.int64], uv: NDArray[np.float64]
) -> NDArray[np.float64]:
    result: NDArray[np.float64] = clip.motion.filmed(
        np.full(len(frames), v), frames, uv
    )
    return result

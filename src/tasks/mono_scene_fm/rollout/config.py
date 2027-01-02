"""The settings of E038, the condition E that corrects itself over several steps.

Every size is in ``configs/e038.json``, none has a default. The name of a value that nobody
has chosen yet is in ``undecided``, and something stands there for now. The run does not
begin before all are chosen. Two other trainings have a name of their own, so that nothing
goes on from their weights, and may begin:

    PILOT    the first part of the run, without the fall of the learning rate. The weights
             of the losses are measured with what it has learned, and its own stay as
             they were
    TRIAL    a few updates of every kind on a few views, to try the code
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from typing import Any, Literal

from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt

from ..redraw.marks import LOOK
from ..selfcorrect.config import (
    CONFIGS,
    Common,
    ContactSettings,
    PhysicsSettings,
    Share,
    Strict,
    values_in,
)
from .motion import PlayerSettings
from .rope import BOUND

NAME, PILOT, TRIAL = "e038-rollout", "e038-pilot", "e038-trial"
PATHS = {NAME: CONFIGS / "e038.json", PILOT: CONFIGS / "e038-pilot.json"}


class FootSettings(Strict):
    """Of the head that says how each foot stands."""

    table_sha256: str  # of ``foot_teacher.VERSION``
    state_weight: NonNegativeFloat


class PlayerWeights(Strict):
    """Of ``motion.player_losses``, by the same names."""

    pelvis: NonNegativeFloat
    turn: NonNegativeFloat
    turn_change: NonNegativeFloat
    floor: NonNegativeFloat
    slide: NonNegativeFloat


class Config(Common):
    name: Literal["e038-rollout", "e038-pilot", "e038-trial"]
    undecided: tuple[str, ...]  # dotted names of what is in ``record`` and not chosen
    events: ContactSettings
    physics: PhysicsSettings
    feet: FootSettings
    players: PlayerSettings
    player_weights: PlayerWeights

    # The kinds of the draws, see ``schedule``. All steps that a kind may have are alike.
    steps_drawn: Literal["uniform"]
    first: Share  # of all draws
    rollout: float = Field(gt=0, le=1)  # of the other ones, at the end of the rise
    rollout_rise: tuple[PositiveInt, PositiveInt]  # updates: none up to the first one
    basic_history: Share  # of the draws of a later step alone, with an estimate to read
    visual: Share  # of the rollouts, after ``visual_after`` updates
    visual_after: PositiveInt
    # The same at every validation, so that its losses can be compared from the first one
    # to the last, and so that there are always some of every kind.
    validation_rollout: Share  # of the draws that are not the first step

    # How the network reads its last estimate.
    image_rope_base: float = Field(gt=1)
    geometry_gate: float  # at the start, the same in all channels of every layer
    visual_gate: float  # likewise, and at every time

    nll_weight: NonNegativeFloat  # of one mean over all valid points
    nll_pixels: PositiveFloat  # an error in the image that counts as 1
    nll_metres: PositiveFloat  # the same of a depth
    # Of an error in these units. The smallest one is its inverse, and the first is 1.
    largest_variance: float = Field(gt=1)
    spread_init_std: PositiveFloat  # of the weights that give the variances

    # ``schedule`` leads from ``learning_rate`` to the tuned one, where the drawings
    # begin. From there on the body has that, and what only a drawing reaches the last.
    tuned_learning_rate: PositiveFloat
    visual_learning_rate: PositiveFloat
    tuning_schedule: Literal["constant"]

    def model_post_init(self, context: object) -> None:
        super().model_post_init(context)
        for name in self.undecided:
            part: Any = self.record()
            for key in name.split("."):
                if not isinstance(part, dict) or key not in part:
                    raise ValueError(f"Undecided, but no setting: {name}")
                part = part[key]
        if len(set(self.undecided)) != len(self.undecided):
            raise ValueError("Undecided twice")
        if self.heads != 2 * BOUND or (self.width // self.heads) % 8:
            raise ValueError(f"Expected {2 * BOUND} heads of a multiple of 8")
        if self.rollout_rise[0] >= self.rollout_rise[1]:
            raise ValueError("Expected the updates where the rollouts begin and stay")
        if not self.warmup_updates < self.visual_after:
            raise ValueError("Expected a warmup, and drawings at some time after it")
        if self.updates is not None:
            pilot = self.updates <= self.rollout_rise[0]
            whole = self.visual_after < self.updates
            if not (pilot if self.name == PILOT else whole):
                raise ValueError(f"{self.name}: {self.updates} updates")
        if self.tuned_learning_rate > self.learning_rate:
            raise ValueError("The tuning is not faster than the training before it")

    def record(self) -> dict[str, Any]:
        """How a drawing looks is a setting too. Its values are beside what draws them."""
        look = {k: as_json(v) for k, v in asdict(LOOK).items()}
        found: dict[str, Any] = super().record() | dict(drawing_look=look)
        return found

    @property
    def contacts_sha256(self) -> str:
        """Of the table with the contacts."""
        if self.events.table_sha256 is None:
            raise ValueError(f"{self.name}: no table of the contacts has been chosen")
        return str(self.events.table_sha256)

    @property
    def log_variance(self) -> tuple[float, float]:
        limit = math.log(self.largest_variance)
        return -limit, limit

    def require_decided(self) -> None:
        super().require_decided()
        if self.undecided and self.name == NAME:
            found = ", ".join(self.undecided)
            raise ValueError(f"{self.name} cannot train, not decided: {found}")


def little(cfg: Config) -> Config:
    """With a network that a CPU can run, to try a command from its start to its end."""
    size = dict(width=96, layers=2, redraw_layers=(2,), ffn_width=128)
    found: Config = Config.model_validate(cfg.model_dump() | size)
    return found


def as_json(value: Any) -> Any:
    return [as_json(x) for x in value] if isinstance(value, tuple) else value


def load(name: str = NAME) -> Config:
    """Of ``PATHS``. The trial is made from the run, see ``study``."""
    cfg: Config = Config.model_validate_json(json.dumps(values_in(PATHS[name])))
    return cfg

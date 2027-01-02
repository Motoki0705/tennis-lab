"""The settings of E038, the condition E that corrects itself over several steps.

Every size is in ``configs/e038.json``, none has a default. The name of a value that nobody
has chosen yet is in ``undecided``. A test or a timing runs with the value that stands
there for now, and a training stops, see ``Config.require_decided``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt

from ..selfcorrect.config import (
    CONFIGS,
    Common,
    EventSettings,
    PhysicsSettings,
    Share,
)
from .rope import BOUND

NAME = "e038-rollout"
PATH = CONFIGS / "e038.json"
Steps = tuple[PositiveInt, PositiveInt]  # the first and the last one, both included
Question = Literal[
    "1_likelihood",
    "2_history",
    "3_visual",
    "4_geometry",
    "5_contacts_and_physics",
    "not_listed",  # there, and open all the same
]


class Config(Common):
    name: Literal["e038-rollout"]
    # Dotted names of settings in this file whose values are not chosen, by the open
    # question of #5081 §3.6 that they belong to.
    undecided: dict[Question, tuple[str, ...]]
    events: EventSettings
    physics: PhysicsSettings
    # Parts of the design that do not exist here: there is no head for the state of the
    # feet with a teacher for it, and there are no losses of the motion of the players.
    foot_states: None
    player_physics: None

    # The kinds of the draws, see ``schedule``.
    first: Share  # of all draws
    rollout: Share  # of the other ones, at the end of the rise
    rollout_rise: tuple[PositiveInt, PositiveInt]  # updates: none up to the first one
    rollout_steps: Steps
    rollout_history: Literal["none", "before"]  # what the head of a rollout reads
    basic_steps: Steps
    basic_history: Share  # of the draws without a rollout, with an estimate to read
    # Where that comes from: a prediction of the step before, or of the same step.
    basic_history_from: Literal["before", "same"]
    visual: Share  # of the rollouts, after ``visual_after`` updates
    visual_after: PositiveInt

    # How the network reads the points of its last estimate.
    rope_periods: tuple[PositiveFloat, PositiveFloat]  # patches, in equal ratios
    hidden_at: Literal["entry"]  # of every layer, before it reads the video
    hidden_gate: Literal["channels"]  # of each layer, from zero on

    nll_weight: NonNegativeFloat
    # One mean over all valid points, or one of the ball and one of all joints.
    nll_mean: Literal["points", "ball_and_joints"]
    nll_pixels: PositiveFloat  # an error in the image that counts as 1
    nll_metres: PositiveFloat  # the same of a depth
    # Of an error in these units. The smallest one is its inverse, and the first is 1.
    largest_variance: float = Field(gt=1)
    spread_init_std: PositiveFloat  # of the weights that give the variances

    # What only a drawing reaches: warms up by itself, and falls to zero with the rest.
    visual_learning_rate: PositiveFloat
    visual_warmup_updates: PositiveInt
    marks: Literal["sides"]  # of the contacts in a drawing, see ``redraw.marks.LOOK``
    visual_gate: Literal["zero"]  # at the start, as of every other residual

    def model_post_init(self, context: object) -> None:
        super().model_post_init(context)
        values = self.model_dump()
        names = [name for found in self.undecided.values() for name in found]
        for name in names:
            part: Any = values
            for key in name.split("."):
                if not isinstance(part, dict) or key not in part:
                    raise ValueError(f"Undecided, but no setting: {name}")
                part = part[key]
        if len(set(names)) != len(names):
            raise ValueError("Undecided twice")
        if self.heads != 2 * BOUND or (self.width // self.heads) % 8:
            raise ValueError(f"Expected {2 * BOUND} heads of a multiple of 8")
        (a, b), (c, d) = self.basic_steps, self.rollout_steps
        if not (1 < a <= b <= self.steps and c <= d < self.steps):
            raise ValueError("The first step is a kind of its own, and no step is last")
        if self.rollout_rise[0] >= self.rollout_rise[1]:
            raise ValueError("Expected the updates where the rollouts begin and stay")
        if self.rope_periods[0] >= self.rope_periods[1]:
            raise ValueError("Expected the shortest period and then the longest one")
        if self.updates is not None and not (
            self.visual_after + self.visual_warmup_updates < self.updates
        ):
            raise ValueError("No updates with a drawing after the warmup for them")

    @property
    def log_variance(self) -> tuple[float, float]:
        limit = math.log(self.largest_variance)
        return -limit, limit

    def require_decided(self) -> None:
        super().require_decided()
        if self.undecided:
            found = "; ".join(f"{q}: {', '.join(n)}" for q, n in self.undecided.items())
            raise ValueError(f"{self.name} cannot train, not decided: {found}")


def load(path: Path = PATH) -> Config:
    cfg: Config = Config.model_validate_json(path.read_bytes())
    return cfg

"""The settings of E035, and of the conditions of E036 that are compared with it.

Every size is in ``configs/e035.json``, none has a default. The file of a condition names
the file that it starts ``from`` and holds only what differs. E035 itself is condition C.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
)

from ..configuration.flow import FeatureSpec

NAME = "e035-selfcorrect"
SMOKE = "e035-smoke"  # the same with few views and updates, see ``scope``
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PATH = CONFIGS / "e035.json"
CONDITIONS = {
    NAME: PATH,
    **{
        name: CONFIGS / f"{name}.json"
        for name in ("e036-a", "e036-b", "e036-d", "e036-e")
    },
}

# Trainings of several conditions in one job, see ``run.train``. The first one draws, if
# any of them does.
TOGETHER = {"e036-ae": ("e036-e", "e036-a")}

Share = Annotated[float, Field(ge=0, lt=1)]


class Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )


class ContactSettings(Strict):
    """Contacts, their hitters and what these can reach. Seconds and metres."""

    # False while some of these are not chosen yet. Nothing trains with them.
    decided: bool
    table_sha256: str | None  # of ``allmatch-events-v1``

    sigma: PositiveFloat  # of the Gaussian around a contact
    # By kind: shot, bounce, net.
    positive: tuple[PositiveFloat, PositiveFloat, PositiveFloat]  # weight of a contact
    prior: tuple[Share, Share, Share]  # what the head says before it learns
    tte_window: PositiveFloat  # the time until a contact counts so close to it
    tte_scale: PositiveFloat

    # The ball at a contact comes from the flight on each side of it: from frames of
    # that side that are at least the gap and at most the window away.
    side_gap: NonNegativeFloat
    side_window: PositiveFloat
    side_frames: Annotated[int, Field(ge=2)]
    drag: NonNegativeFloat  # per metre
    reach: tuple[NonNegativeFloat, PositiveFloat]  # from the wrist to the ball

    event_weight: NonNegativeFloat  # of the heat map and of the time until contacts
    tte_weight: NonNegativeFloat  # of the latter within it
    hitter_weight: NonNegativeFloat
    reach_weight: NonNegativeFloat


class EventSettings(ContactSettings):
    """And the loss of the reach that the conditions of E036 have."""

    reach_scale: PositiveFloat
    # Weight of a reach with one such flight, beside 1 with both.
    one_side: Annotated[float, Field(ge=0, le=1)]


class PhysicsSettings(Strict):
    """How the ball flies between contacts, and passes through them."""

    decided: bool
    clear: PositiveFloat  # seconds beside a contact that no difference uses
    lags: tuple[PositiveInt, ...]  # frames, of the differences for the velocity
    stride: PositiveInt  # frames on each side, of the difference for the acceleration
    radius: PositiveFloat
    restitution: tuple[Share, Share]  # up over down. A bounce between these is free
    floor_allowance: NonNegativeFloat

    velocity_scale: PositiveFloat  # m/s
    dynamics_scale: PositiveFloat  # m
    height_scale: PositiveFloat  # m
    bounce_scale: PositiveFloat  # m/s
    contact_scale: PositiveFloat  # m

    velocity_weight: NonNegativeFloat
    dynamics_weight: NonNegativeFloat
    bounce_weight: NonNegativeFloat
    contact_weight: NonNegativeFloat
    floor_weight: NonNegativeFloat


class Common(Strict):
    """What every training of this kind sets, also that of ``rollout``."""

    name: str
    seed: int
    # The run whose draws of times, kinds and left out layers this one repeats.
    draws_of: str
    features: FeatureSpec
    flipped: str  # the version with the features of the mirrored training views
    # How the training views are on disk and in RAM: as they are, or as the codes that
    # E037 has chosen. The network gets BF16 from each, and the views that are scored
    # always are BF16.
    grids: Literal["BF16", "Q1"]
    events: ContactSettings | None  # heads for contacts and hitters, and their losses
    physics: PhysicsSettings | None  # losses of the flight

    width: PositiveInt
    heads: PositiveInt
    layers: PositiveInt
    ffn_width: PositiveInt
    redraw_layers: tuple[PositiveInt, ...]  # counted from 1
    rope_max_rad_per_s: PositiveFloat
    rope_base: Annotated[float, Field(gt=1)]

    steps: PositiveInt  # of Euler
    draws: PositiveInt  # of time and noise per update, from one view
    dropout: Share
    stochastic_depth: Share  # of the last layer, proportional to the depth before it

    static_weight: NonNegativeFloat
    projection_weight: NonNegativeFloat
    fk_weight: NonNegativeFloat

    learning_rate: PositiveFloat
    weight_decay: NonNegativeFloat
    clip_norm: PositiveFloat
    warmup_updates: PositiveInt
    schedule: Literal["cosine"]
    # Set after the timing and before the first update. Nothing trains without it.
    updates: PositiveInt | None
    ema_decays: tuple[Share, ...]
    scored_ema: Share  # fixed before the run, never chosen by a score
    checkpoint_every: PositiveInt
    validate_every: PositiveInt

    def model_post_init(self, _context: object) -> None:
        if self.physics is not None and self.events is None:
            raise ValueError("The physics of a flight needs its contacts")
        if self.events is not None:
            if self.events.reach[0] >= self.events.reach[1]:
                raise ValueError("Expected the least and then the greatest reach")
            if min(self.events.prior) <= 0:
                raise ValueError("Every kind of contact is possible at first")
        if self.physics is not None:
            low, high = self.physics.restitution
            if low > high or not self.physics.lags:
                raise ValueError("Expected a range of bounces, and a lag at least")
        if self.width % self.heads or (self.width // self.heads) % 2:
            raise ValueError("RoPE needs heads of an even size")
        if self.width % 4 or self.features.channels % 4:
            raise ValueError("The positions in an image need a multiple of 4")
        if self.features.kind != "video" or self.features.frame_stride != 2:
            raise ValueError("Expected one grid per two frames")
        layers = self.redraw_layers
        if list(layers) != sorted(set(layers)) or max(layers) > self.layers:
            raise ValueError("Expected the layers that see the drawing, in order")
        if self.scored_ema not in self.ema_decays or len(set(self.ema_decays)) != len(
            self.ema_decays
        ):
            raise ValueError("Expected distinct decays, the scored one among them")
        if self.updates is not None and self.updates <= self.warmup_updates:
            raise ValueError("The cosine needs updates after the warmup")

    @property
    def total(self) -> int:
        """The number of updates, for whatever depends on it."""
        if self.updates is None:
            raise ValueError(f"{self.name}: set updates after the timing")
        for part in (self.events, self.physics):
            if part is not None and not part.decided:
                raise ValueError(
                    f"{self.name}: its {type(part).__name__} are not decided"
                )
        return int(self.updates)

    def require_decided(self) -> None:
        """Every training asks this first, and stops here if a value is still open."""
        _ = self.total

    def record(self) -> dict[str, Any]:
        """As every run writes its settings."""
        found: dict[str, Any] = self.model_dump(mode="json")
        return found


class Config(Common):
    name: Literal[
        "e035-selfcorrect", "e035-smoke", "e036-a", "e036-b", "e036-d", "e036-e"
    ]
    events: EventSettings | None
    visual: bool  # estimates are drawn into the video and read again
    difference: bool  # beside a drawing, what it changed. Else zeros of the same size

    # The steps between two drawings. Training takes the times of the earlier drawing
    # from this and from ``steps``.
    redraw_every: PositiveInt
    pure_noise: Share  # of the draws, without any feedback
    redrawn: Share  # of the other draws, the rest of them sees the projection alone
    first_weight: Share  # of the first prediction, where there is a second one

    def model_post_init(self, context: object) -> None:
        if self.difference and not self.visual:
            raise ValueError("The difference to a drawing needs the drawing")
        super().model_post_init(context)

    def record(self) -> dict[str, Any]:
        """E035 did not know what came after it, so what is as in E035 is left out."""
        later = without_conditions(self.name)
        return {
            key: value
            for key, value in super().record().items()
            if key not in later or value != later[key]
        }


def without_conditions(name: str) -> dict[str, Any]:
    """The settings of E035 for everything that came after it."""
    return dict(
        draws_of=name,
        visual=True,
        difference=True,
        events=None,
        physics=None,
        grids="BF16",
    )


def conditions_of(training: str) -> tuple[str, ...]:
    """What the training of this name trains. Most train the condition they are named by."""
    return TOGETHER.get(training, (training,))


def draws_estimates(cfg: Common) -> bool:
    """Every training does, but for a condition that says otherwise."""
    return not isinstance(cfg, Config) or cfg.visual


Settings = TypeVar("Settings", bound=Common)


def leading(cfgs: Sequence[Settings]) -> Settings:
    """The first of the conditions that train side by side. Its updates are those of all:
    they take the same views in the same order, with the same draws, and need no other
    frames than it does."""
    first = cfgs[0]
    own = {"name", *without_conditions("")} - {"draws_of", "grids"}
    expected = first.model_dump(exclude=own)
    for cfg in cfgs[1:]:
        found = cfg.model_dump(exclude=own)
        if wrong := [key for key in expected if found[key] != expected[key]]:
            raise ValueError(f"{cfg.name} beside {first.name}: another {wrong}")
        if draws_estimates(cfg) and not draws_estimates(first):
            raise ValueError(f"{cfg.name} draws, so it comes before {first.name}")
    return first


def values_in(path: Path) -> dict[str, Any]:
    values: dict[str, Any] = json.loads(path.read_bytes())
    first = values.pop("from", None)
    return values if first is None else values_in(path.parent / first) | values


def load(path: Path = PATH) -> Config:
    values = values_in(path)
    text = json.dumps(without_conditions(values["name"]) | values)
    cfg: Config = Config.model_validate_json(text)
    return cfg

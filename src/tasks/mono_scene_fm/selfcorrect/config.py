"""The settings of E035. Every size is in ``configs/e035.json``, none has a default."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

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
PATH = Path(__file__).resolve().parents[1] / "configs/e035.json"

Share = Annotated[float, Field(ge=0, lt=1)]


class Config(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    name: Literal["e035-selfcorrect", "e035-smoke"]
    seed: int
    features: FeatureSpec
    flipped: str  # the version with the features of the mirrored training views

    width: PositiveInt
    heads: PositiveInt
    layers: PositiveInt
    ffn_width: PositiveInt
    redraw_layers: tuple[PositiveInt, ...]  # counted from 1
    rope_max_rad_per_s: PositiveFloat
    rope_base: Annotated[float, Field(gt=1)]

    # Euler steps, and the steps between two drawings. Training takes the times of the
    # earlier drawing from the same two numbers.
    steps: PositiveInt
    redraw_every: PositiveInt

    draws: PositiveInt  # of time and noise per update, from one view
    pure_noise: Share  # of the draws, without any feedback
    redrawn: Share  # of the other draws, the rest of them sees the projection alone

    dropout: Share
    stochastic_depth: Share  # of the last layer, proportional to the depth before it

    first_weight: Share  # of the first prediction, where there is a second one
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
        return int(self.updates)


def load(path: Path = PATH) -> Config:
    cfg: Config = Config.model_validate_json(path.read_bytes())
    return cfg

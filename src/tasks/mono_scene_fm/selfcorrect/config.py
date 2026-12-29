"""The settings of E035, and of the conditions of E036 that are compared with it.

Every size is in ``configs/e035.json``, none has a default. The file of a condition names
the file that it starts ``from`` and holds only what differs. E035 itself is condition C.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal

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
    **{name: CONFIGS / f"{name}.json" for name in ("e036-a", "e036-b")},
}

Share = Annotated[float, Field(ge=0, lt=1)]


class Config(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    name: Literal["e035-selfcorrect", "e035-smoke", "e036-a", "e036-b"]
    seed: int
    # The run whose draws of times, kinds and left out layers this one repeats.
    draws_of: str
    visual: bool  # estimates are drawn into the video and read again
    difference: bool  # beside a drawing, what it changed. Else zeros of the same size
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
        if self.difference and not self.visual:
            raise ValueError("The difference to a drawing needs the drawing")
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

    def record(self) -> dict[str, Any]:
        """As every run writes its settings. E035 did not know what came after it, so
        what is as in E035 is left out."""
        later = without_conditions(self.name)
        return {
            key: value
            for key, value in self.model_dump(mode="json").items()
            if key not in later or value != later[key]
        }


def without_conditions(name: str) -> dict[str, Any]:
    """The settings of E035 for everything that came after it."""
    return dict(draws_of=name, visual=True, difference=True)


def values_in(path: Path) -> dict[str, Any]:
    values: dict[str, Any] = json.loads(path.read_bytes())
    first = values.pop("from", None)
    return values if first is None else values_in(path.parent / first) | values


def load(path: Path = PATH) -> Config:
    values = values_in(path)
    text = json.dumps(without_conditions(values["name"]) | values)
    cfg: Config = Config.model_validate_json(text)
    return cfg

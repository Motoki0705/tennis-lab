"""All experimental sizes are explicit, including the visual projection."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
)


class FlowConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    purpose: Literal["smoke", "production"]
    width: PositiveInt
    heads: PositiveInt
    layers: PositiveInt
    rope_max_rad_per_s: PositiveFloat
    rope_base: Annotated[float, Field(gt=1)]
    steps: PositiveInt
    tau: Literal["uniform", "logit_normal"]
    projection: Literal["linear", "factorized"]
    projection_rank: PositiveInt | None
    updates: PositiveInt
    learning_rate: PositiveFloat
    warmup_updates: NonNegativeInt
    schedule: Literal["constant", "cosine"]
    ema_decay: Annotated[float, Field(ge=0, lt=1)] | None
    checkpoint_every: PositiveInt
    validate_every: PositiveInt

    @property
    def generation_weights(self) -> Literal["model", "ema"]:
        return "model" if self.ema_decay is None else "ema"

    def model_post_init(self, __context: object) -> None:
        if self.width % 4 or self.width % (2 * self.heads):
            raise ValueError(
                "Spatial sinusoids need 4 | width and RoPE needs even head size"
            )
        if (self.projection == "factorized") != (self.projection_rank is not None):
            raise ValueError("Set a rank only for a factorized visual projection")
        if self.warmup_updates > self.updates:
            raise ValueError("warmup_updates exceeds the update budget")
        if self.schedule == "cosine" and max(1, self.warmup_updates) >= self.updates:
            raise ValueError("cosine needs at least one update after the peak")

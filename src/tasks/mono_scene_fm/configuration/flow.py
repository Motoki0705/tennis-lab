"""All experimental sizes are explicit, including the visual projection."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, PositiveFloat, PositiveInt


class FlowConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    purpose: Literal["smoke", "production"]
    width: PositiveInt
    heads: PositiveInt
    layers: PositiveInt
    steps: PositiveInt
    tau: Literal["uniform", "logit_normal"]
    projection: Literal["linear", "factorized"]
    projection_rank: PositiveInt | None
    updates: PositiveInt
    learning_rate: PositiveFloat
    checkpoint_every: PositiveInt
    validate_every: PositiveInt

    def model_post_init(self, __context: object) -> None:
        if self.width % 4 or self.width % (2 * self.heads):
            raise ValueError(
                "Spatial sinusoids need 4 | width and RoPE needs even head size"
            )
        if (self.projection == "factorized") != (self.projection_rank is not None):
            raise ValueError("Set a rank only for a factorized visual projection")

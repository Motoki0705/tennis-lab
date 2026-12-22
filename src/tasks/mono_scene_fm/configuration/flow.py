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


class FeatureSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    version: Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")]
    backbone: str
    revision: Annotated[str, Field(pattern="^[a-f0-9]{40}$")]
    dim: PositiveInt
    kind: Literal["lm", "vit"]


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
    tau: Literal["uniform", "logit_normal", "zero_mix"] | None
    projection: Literal["linear", "factorized"]
    projection_rank: PositiveInt | None
    updates: PositiveInt
    learning_rate: PositiveFloat
    warmup_updates: NonNegativeInt
    schedule: Literal["constant", "cosine"]
    ema_decay: Annotated[float, Field(ge=0, lt=1)] | None
    checkpoint_every: PositiveInt
    validate_every: PositiveInt

    # Values for the original E002 and S3 files, which predate these fields.
    method: Literal["fm", "diffusion", "regression"] = "fm"
    loss: Literal["grouped", "split"] = "grouped"
    static_weight: Annotated[float, Field(ge=0)] = 1.0
    projection_weight: Annotated[float, Field(ge=0)] = 0.0
    dropout: Annotated[float, Field(ge=0, lt=1)] = 0.0
    weight_decay: Annotated[float, Field(ge=0)] = 0.01
    exclude_from_decay: bool = False
    seed: NonNegativeInt = 42
    features: tuple[FeatureSpec, ...] = ()

    @property
    def feature_dims(self) -> tuple[int, ...]:
        return tuple(f.dim for f in self.features) or (2048,)

    @property
    def generation_weights(self) -> Literal["model", "ema"]:
        return "model" if self.ema_decay is None else "ema"

    def model_post_init(self, __context: object) -> None:
        if len({f.version for f in self.features}) != len(self.features):
            raise ValueError("Duplicate feature version")
        if (self.method == "regression") != (self.tau is None):
            raise ValueError("Only regression requires tau=null")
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

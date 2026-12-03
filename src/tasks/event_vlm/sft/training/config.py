"""Settings for single-device M4 A1 fine-tuning."""

from pydantic import BaseModel, ConfigDict, Field


class TrainingConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    rank: int = Field(gt=0)
    alpha: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)
    learning_rate: float = Field(gt=0)
    warmup_ratio: float = Field(ge=0, lt=1)
    gradient_accumulation: int = Field(gt=0)
    epochs: int = Field(ge=1, le=3)
    seed: int = Field(ge=0, le=2**32 - 1)
    max_length: int = Field(gt=0)
    checkpoint_every_seconds: int = Field(gt=0, lt=1800)

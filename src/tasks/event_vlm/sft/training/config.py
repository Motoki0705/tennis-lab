"""Settings for single-device label-only fine-tuning."""

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from src.tasks.event_vlm.vlm_inputs import MODEL_SPECS
from src.tasks.event_vlm.vlm_inputs.processors import ModelSpec

TrainingModel = Literal["M2", "M4"]
TRAINING_MODELS = get_args(TrainingModel)


def training_model_spec(model: str) -> ModelSpec:
    if model not in TRAINING_MODELS:
        raise ValueError(f"Unsupported A1 training model: {model}. Choose M2 or M4.")
    return MODEL_SPECS[model]


class TrainingConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    model: TrainingModel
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

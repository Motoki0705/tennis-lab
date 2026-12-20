"""Names and storage paths for explicitly selected pipeline recipes."""

from pathlib import Path
from typing import Final, Literal

from src.tennis_scene.pipeline.runtime.model_assets import (
    LEGACY_PEOPLE_MODELS,
    DetectorName,
    PoseName,
)

STANDARD_RECIPE: Final = "standard"
RecipeName = Literal["standard"]


def parse_recipe(value: object) -> RecipeName:
    if value != STANDARD_RECIPE:
        raise ValueError(f"Unknown pipeline recipe: {value!r}")
    return STANDARD_RECIPE


def recipe_directory(root: Path, *, people_models: tuple[DetectorName, PoseName] | None = None) -> Path:
    if people_models is None or people_models == LEGACY_PEOPLE_MODELS:
        return root
    return root / "people-models" / "+".join(people_models)

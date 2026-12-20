from pathlib import Path

import pytest

from src.synthetic_data_generation.dataset.court.scale import publication
from src.synthetic_data_generation.dataset.court.scale.recipes import ProductionRecipe

RECIPE_PATH = Path(
    "src/synthetic_data_generation/configs/dataset/court/"
    "scale_stratified_counter_production_v1.json"
)


@pytest.fixture
def production():
    return ProductionRecipe.from_dict(publication.read_json(RECIPE_PATH))

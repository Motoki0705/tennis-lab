import json
from pathlib import Path

import pytest

from src.synthetic_data_generation.dataset.court.scale.core import (
    GeometryRecipe,
    digest,
    stable_id,
)
from src.synthetic_data_generation.dataset.court.scale.curves import ArcMap, Curve
from src.synthetic_data_generation.dataset.court.scale.planning import point_record
from src.synthetic_data_generation.dataset.court.scale.strategies import (
    strategy_definition,
)


def common_sample_geometry(plan, layout):
    """Complete the fixed authority fixture using the common point contract.

    The source, expected curves/views and trajectory IDs were frozen with the
    historical importer. They are never obtained from the restored validator.
    Rebuilding common samples after mutations ensures an authority comparison,
    rather than a stale point/hash, is what rejects the altered saved geometry.
    """
    recipe = GeometryRecipe.from_dict(plan["recipe"])
    plan["recipe_sha256"] = digest(plan["recipe"])
    for group in plan["trajectory_groups"]:
        curve = Curve.from_dict(group["curve"])
        arc = ArcMap.freeze(curve, recipe)
        group["arc_map"] = arc.to_dict()
        group["samples"] = []
        for q in arc.fractions(plan["density_level"]):
            record = point_record(
                curve=curve,
                arc=arc,
                q=q,
                trajectory_id=group["trajectory_id"],
                view=group["view"],
                seed=plan["generation_seed"],
                recipe=recipe,
                layout=layout,
            )
            record["scale"]["comparison_pair_id"] = stable_id(
                "comparison_pair",
                plan["scene_id"],
                plan["scene_geometry_id"],
                plan["method"],
                plan["generation_seed"],
                group["provenance"],
                [q.numerator, q.denominator],
            )
            group["samples"].append(record)


@pytest.fixture(scope="module")
def saved_plan_authority():
    # Keep only the independent source/geometry oracle on disk, without large
    # arc tables, derived sparse projections, images or a generating API.
    path = Path(__file__).with_name("fixtures") / "saved_train_authority.json"
    value = json.loads(path.read_text())
    # Numeric-runtime rejection is already covered by test_scale_publication;
    # this fixture pins the historical geometry, not the CI installation.
    value["strategy"] = strategy_definition()
    return value

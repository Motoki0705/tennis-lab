from src.synthetic_data_generation.dataset.court.scale.planning import (
    build_candidate_plan,
)
from tests.support.scale_production import production as production


def candidate(production, cameras, layout):
    return build_candidate_plan(
        scene_id="fixture",
        method=production.method,
        recipe=production.geometry,
        seed=24,
        trajectory_count=3,
        density_level=0,
        cameras=cameras,
        layout=layout,
    )

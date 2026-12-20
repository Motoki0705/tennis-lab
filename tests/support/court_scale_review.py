from types import SimpleNamespace

import numpy as np
import pytest

from src.synthetic_data_generation.dataset.court.scale import publication
from src.synthetic_data_generation.dataset.court.scale.core import (
    GeometryRecipe,
    QualityPolicy,
    TrajectoryMethod,
)
from src.synthetic_data_generation.dataset.court.scale.planning import (
    build_candidate_plan,
)
from src.synthetic_data_generation.rendering.nht import NHTRenderArrays


@pytest.fixture
def versions(tmp_path, captured_cameras, multi_court_layout, monkeypatch):
    monkeypatch.setattr(
        publication.AlignmentResult,
        "from_dict",
        lambda _: SimpleNamespace(layout=multi_court_layout),
    )
    paths = []
    for method in (TrajectoryMethod.STRATIFIED_COUNTER, TrajectoryMethod.SOBOL):
        plan = build_candidate_plan(
            scene_id="B00",
            method=method,
            recipe=GeometryRecipe(width=80, height=48, base_step_m=8),
            seed=24,
            trajectory_count=3,
            density_level=0,
            cameras=captured_cameras,
            layout=multi_court_layout,
        )
        rejected_group = plan["trajectory_groups"][0]["trajectory_id"]

        def render(scene, records, rejected_group=rejected_group):
            for r in records:
                shape = (r["height"], r["width"], 1)
                yield (
                    r["sample_id"],
                    NHTRenderArrays(
                        rgb=np.full((*shape[:2], 3), 0.5, dtype=np.float32),
                        alpha=np.full(
                            shape,
                            float(r["trajectory_id"] != rejected_group),
                            dtype=np.float32,
                        ),
                        depth=np.ones(shape, dtype=np.float32),
                    ),
                )

        request = publication.freeze_request(
            tmp_path,
            plans=[plan],
            assets=[{"scene_id": "B00", "alignment": {}}],
            quality=QualityPolicy(),
            renderer={"schema": "fixture_renderer_v1"},
        )
        paths.append(publication.execute_request(tmp_path, request, render))
    return paths

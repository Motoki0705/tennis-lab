import sys
from pathlib import Path

from src.synthetic_data_generation.dataset.court.scale import publication
from src.synthetic_data_generation.dataset.court.scale.core import (
    digest,
)
from src.synthetic_data_generation.scripts import generate_court_scale
from tests.support.scale_production import RECIPE_PATH
from tests.support.scale_production import production as production
from tests.unit.synthetic_data_generation.dataset.court.conftest import (
    captured_cameras as captured_cameras,
)
from tests.unit.synthetic_data_generation.dataset.court.conftest import (
    multi_court_layout as multi_court_layout,
)


def test_production_cli_freezes_the_named_recipe(
    production, tmp_path, captured_cameras, multi_court_layout, monkeypatch
):
    (tmp_path / "scenes").mkdir()
    root = tmp_path / "out"
    monkeypatch.setattr(
        generate_court_scale,
        "renderer_fingerprint",
        lambda: {"schema": "fixture_renderer_v1"},
    )
    monkeypatch.setattr(
        generate_court_scale,
        "load_scene_inputs",
        lambda *a, **kw: {
            "scene_id": "fixture",
            "layout": multi_court_layout,
            "cameras": captured_cameras,
            "replay_configuration": None,
            "asset": {"scene_id": "fixture", "alignment": {}},
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_court_scale",
            "plan",
            "--scenes-root",
            str(tmp_path / "scenes"),
            "--scenes",
            "fixture",
            "--output-root",
            str(root),
            "--production-recipe",
            str(RECIPE_PATH),
            "--generation-seed",
            "42",
            "--trajectory-count",
            "1",
            "--density-level",
            "0",
        ],
    )
    generate_court_scale.main()
    frozen = publication.read_json(
        Path(publication.read_json(root / "planned-requests.json")["requests"][0])
    )
    assert frozen["schema"] == publication.PRODUCTION_REQUEST_SCHEMA
    assert frozen["recipe_sha256"] == digest(production.to_dict())
    assert frozen["production_recipe"] == production.to_dict()

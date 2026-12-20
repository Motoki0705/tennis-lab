import sys
from dataclasses import replace

import numpy as np
import pytest

from src.synthetic_data_generation.dataset.court.scale import publication, quality
from src.synthetic_data_generation.dataset.court.scale.core import (
    D5_RULE_VERSION,
    digest,
)
from src.synthetic_data_generation.dataset.court.scale.recipes import ProductionRecipe
from src.synthetic_data_generation.rendering.nht import NHTRenderArrays
from src.synthetic_data_generation.scripts import generate_court_scale
from tests.support.scale_production import RECIPE_PATH
from tests.support.scale_production import production as production
from tests.support.synthetic_data_generation.dataset.court.scale_production_fixtures import (
    candidate,
)


def test_production_recipe_is_complete_and_keeps_all_values_in_its_hash(production):
    raw = production.to_dict()
    assert raw == publication.read_json(RECIPE_PATH)
    assert raw["method"] == "stratified_counter"
    assert raw["geometry"]["hull_expansion_percent"] == 0.0
    assert raw["geometry"]["hull_margin_m"] == 0.5
    assert raw["geometry"]["hfov_degrees"] == [75.0, 92.5, 110.0]
    assert raw["geometry"]["jitter_radius_m"] == 1.0
    assert raw["jitter"] == "stable_point_uniform_area_disk_v1"
    assert raw["quality"]["rule_version"] == D5_RULE_VERSION
    # Resolution/arc precision are also part of the recipe, not just D2/D5/D6.
    changed = replace(production, geometry=replace(production.geometry, width=80))
    assert digest(changed.to_dict()) != digest(raw)
    assert digest(raw) != digest(raw["geometry"])


@pytest.mark.parametrize(
    "section,key,value",
    [
        (None, "method", "sobol"),
        (None, "name", "stratified_counter_production_v2"),
        (None, "jitter", "index_randomness"),
        ("geometry", "hull_expansion_percent", 5.0),
        ("geometry", "hull_margin_m", 0.0),
        ("geometry", "hfov_degrees", [60, 90, 110]),
        ("geometry", "jitter_radius_m", 0.0),
        ("quality", "minimum_target_visible_kp", 3),
        ("quality", "maximum_roi_hole_fraction", 0.02),
        ("quality", "rule_version", "unknown_rule"),
        ("quality", "schema", "court_scale_quality_policy_v1"),
    ],
)
def test_production_recipe_rejects_policy_changes(production, section, key, value):
    raw = production.to_dict()
    (raw if section is None else raw[section])[key] = value
    with pytest.raises(ValueError):
        ProductionRecipe.from_dict(raw)


@pytest.mark.parametrize(
    "section,key",
    [(None, "method"), ("geometry", "width"), ("quality", "rule_version")],
)
def test_production_recipe_has_no_missing_field_defaults(production, section, key):
    raw = production.to_dict()
    del (raw if section is None else raw[section])[key]
    with pytest.raises(ValueError, match="requires|keys"):
        ProductionRecipe.from_dict(raw)


@pytest.mark.parametrize(
    "kp,holes,reasons",
    [
        (0, 0.0, ["target_visible_kp_below_explicit_threshold"]),
        (3, 0.0, ["target_visible_kp_below_explicit_threshold"]),
        (4, 0.0, []),
        (4, 0.01, []),
        (4, np.nextafter(0.01, 1.0), ["roi_holes_above_explicit_threshold_or_no_roi"]),
        (4, None, ["roi_holes_above_explicit_threshold_or_no_roi"]),
        (
            0,
            None,
            [
                "target_visible_kp_below_explicit_threshold",
                "roi_holes_above_explicit_threshold_or_no_roi",
            ],
        ),
    ],
)
def test_d5_boundaries_ignore_visible_points_from_other_courts(
    production, kp, holes, reasons
):
    qa = {
        "all_visible_kp": 14,
        "target_visible_kp": kp,
        "roi_hole_fraction": holes,
        "roi_alpha_lt_0_9": 1.0,
    }
    assert quality.quality_rejection_reasons(qa, production.quality) == reasons


def test_empty_roi_is_rejected_after_renderer_visibility(
    production, captured_cameras, multi_court_layout, monkeypatch
):
    small = replace(
        production,
        geometry=replace(production.geometry, width=80, height=48, base_step_m=8),
    )
    plan = candidate(small, captured_cameras, multi_court_layout)
    record = next(
        s for g in plan["trajectory_groups"] for s in g["samples"] if not s["reasons"]
    )
    h, w = record["height"], record["width"]
    monkeypatch.setattr(quality, "roi_mask", lambda *_: np.zeros((h, w), dtype=bool))
    evaluated = quality.evaluate_render(
        record,
        NHTRenderArrays(
            rgb=np.ones((h, w, 3), dtype=np.float32),
            alpha=np.ones((h, w, 1), dtype=np.float32),
            depth=np.ones((h, w, 1), dtype=np.float32),
        ),
        layout=multi_court_layout,
        policy=production.quality,
        near_plane_m=production.geometry.near_plane_m,
    )
    assert evaluated["qa"]["roi_pixels"] == 0
    assert evaluated["qa"]["roi_hole_fraction"] is None
    assert "roi_holes_above_explicit_threshold_or_no_roi" in evaluated["reasons"]


def test_production_cli_requires_explicit_selection_and_rejects_comparison_overrides(
    production, tmp_path, monkeypatch
):
    (tmp_path / "scenes").mkdir()
    comparison = tmp_path / "comparison.json"
    comparison.write_text("{}")
    common = [
        "generate_court_scale",
        "plan",
        "--scenes-root",
        str(tmp_path / "scenes"),
        "--scenes",
        "B00",
        "--output-root",
        str(tmp_path / "out"),
        "--generation-seed",
        "42",
        "--trajectory-count",
        "6",
        "--density-level",
        "0",
    ]
    monkeypatch.setattr(sys, "argv", common)
    with pytest.raises(SystemExit):
        generate_court_scale.main()
    monkeypatch.setattr(
        sys,
        "argv",
        [*common, "--production-recipe", str(RECIPE_PATH), "--methods", "sobol"],
    )
    with pytest.raises(SystemExit):
        generate_court_scale.main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *common,
            "--production-recipe",
            str(RECIPE_PATH),
            "--quality",
            str(comparison),
        ],
    )
    with pytest.raises(ValueError, match="comparison overrides"):
        generate_court_scale.main()

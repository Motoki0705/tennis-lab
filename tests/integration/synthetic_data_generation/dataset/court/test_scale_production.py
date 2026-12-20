import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.synthetic_data_generation.dataset.court.sample_store import open_court_store
from src.synthetic_data_generation.dataset.court.scale import publication
from src.synthetic_data_generation.dataset.court.scale.core import (
    D5_RULE_VERSION,
    QualityPolicy,
    canonical_bytes,
    digest,
)
from src.synthetic_data_generation.rendering.nht import NHTRenderArrays
from src.utils.data.image_record_store import file_sha256
from tests.support.scale_production import production as production
from tests.support.synthetic_data_generation.dataset.court.scale_production_fixtures import (
    candidate,
)
from tests.unit.synthetic_data_generation.dataset.court.conftest import (
    captured_cameras as captured_cameras,
)
from tests.unit.synthetic_data_generation.dataset.court.conftest import (
    multi_court_layout as multi_court_layout,
)


def test_production_qa_membership_and_versioned_cache_cannot_reuse_legacy_qa(
    production, tmp_path, captured_cameras, multi_court_layout, monkeypatch
):
    monkeypatch.setattr(
        publication.AlignmentResult,
        "from_dict",
        lambda _: SimpleNamespace(layout=multi_court_layout),
    )
    production = replace(
        production,
        geometry=replace(production.geometry, width=80, height=48, base_step_m=8),
    )
    plan = candidate(production, captured_cameras, multi_court_layout)
    assets = [{"scene_id": "fixture", "alignment": {}}]
    calls = []

    def render(scene, records):
        for r in records:
            calls.append(r["sample_id"])
            h, w = r["height"], r["width"]
            # Low alpha is diagnostic only; a wholly empty render must fail D5.
            alpha = 0.0 if len(calls) == 1 else 0.8
            yield (
                r["sample_id"],
                NHTRenderArrays(
                    rgb=np.full((h, w, 3), 0.5, dtype=np.float32),
                    alpha=np.full((h, w, 1), alpha, dtype=np.float32),
                    depth=np.ones((h, w, 1), dtype=np.float32),
                ),
            )

    def freeze(policy, recipe=None):
        return publication.freeze_request(
            tmp_path,
            plans=[plan],
            assets=assets,
            renderer={"schema": "fixture_renderer_v1"},
            quality=policy,
            production_recipe=recipe,
        )

    legacy_path = publication.execute_request(tmp_path, freeze(QualityPolicy()), render)
    calls.clear()
    frozen = freeze(production.quality, production)
    published = publication.execute_request(tmp_path, frozen, render)
    version = publication.load_dataset_version(published, verify_images=True)
    assert version["schema"] == publication.PRODUCTION_VERSION_SCHEMA
    assert version["recipe_sha256"] == digest(production.to_dict())
    assert version["quality_policy_sha256"] == digest(production.quality.to_dict())
    assert version["quality_rule_version"] == D5_RULE_VERSION
    scene = version["scenes"][0]
    counts = scene["counts"]
    assert counts["render_cache_reused"] == 0
    assert counts["geometry_pass"] == len(calls)
    assert counts["qa_rejected"] >= 1
    assert counts["qa_accepted"] + counts["qa_rejected"] == len(calls)
    accepted = publication.read_json(tmp_path / scene["accepted_ids_path"])[
        "sample_ids"
    ]
    assert calls[0] not in accepted
    for entry in scene["stores"]:
        store = open_court_store(tmp_path / entry["path"])
        for i in range(len(store)):
            qa = store.record(i)["qa"]
            assert qa["target_visible_kp"] >= 4
            assert qa["roi_hole_fraction"] <= 0.01
            assert qa["roi_alpha_lt_0_9"] == 1.0
            assert qa["rule_version"] == D5_RULE_VERSION
    assert publication.execute_request(tmp_path, frozen, render) == published
    assert len(calls) == counts["geometry_pass"]
    legacy = publication.load_dataset_version(legacy_path)
    # Pinning a new policy to an old successful QA ledger cannot certify it.
    forged = copy.deepcopy(version)
    forged["scenes"] = legacy["scenes"]
    forged["dataset_version"] = digest(
        {k: v for k, v in forged.items() if k != "dataset_version"}
    )
    invalid = tmp_path / "legacy-qa-as-production.dataset.json"
    invalid.write_bytes(canonical_bytes(forged))
    with pytest.raises(ValueError, match="quality|QA"):
        publication.load_dataset_version(invalid)
    completion = tmp_path / scene["render_caches"][0]["path"]
    damaged = publication.read_json(completion)
    damaged["quality_rule_version"] = "unrecognized_rule"
    completion.write_bytes(canonical_bytes(damaged))
    scene["render_caches"][0]["sha256"] = file_sha256(completion)
    version["dataset_version"] = digest(
        {k: v for k, v in version.items() if k != "dataset_version"}
    )
    invalid.write_bytes(canonical_bytes(version))
    with pytest.raises(ValueError, match="renderer/QA version"):
        publication.load_dataset_version(invalid)


def test_production_request_rejects_different_plan_or_quality(
    production, tmp_path, captured_cameras, multi_court_layout
):
    production = replace(
        production,
        geometry=replace(production.geometry, width=80, height=48, base_step_m=8),
    )
    plan = candidate(production, captured_cameras, multi_court_layout)
    for changed, policy in (
        ({**plan, "method": "sobol"}, production.quality),
        ({**plan, "recipe_sha256": "0" * 64}, production.quality),
        (plan, QualityPolicy()),
    ):
        with pytest.raises(ValueError, match="production recipe"):
            publication.freeze_request(
                tmp_path,
                plans=[changed],
                assets=[{"scene_id": "fixture", "alignment": {}}],
                renderer={"schema": "fixture_renderer_v1"},
                quality=policy,
                production_recipe=production,
            )

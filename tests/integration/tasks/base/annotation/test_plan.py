from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import (
    CampaignPlan,
    LocalAnnotationPlan,
    load_execution_plan,
    load_plan,
    save_plan,
)
from tests.support.tasks.base.annotation.plan_inputs import payload


@pytest.mark.parametrize("input_kind", ["prediction", "blank"])
def test_concurrent_registration_reuses_exact_plan_and_refuses_changes(
    tmp_path: Path, input_kind: str,
) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    raw = payload(layout.root)
    plan: CampaignPlan | LocalAnnotationPlan
    if input_kind == "blank":
        raw.update(schema_version="annotation.local-plan.v1", phase="production", task="opaque-task", input_manifest=raw["selection"], publish_dataset=False)
        for name in ("tasks", "counts", "selection", "preparation"):
            del raw[name]
        plan = LocalAnnotationPlan.model_validate_json(json.dumps(raw))
    else:
        plan = CampaignPlan.model_validate_json(json.dumps(raw))
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(lambda _: save_plan(layout, plan), range(8)))
    assert len(set(paths)) == 1
    assert load_execution_plan(paths[0], expected_digest=plan.sha256) == plan
    if isinstance(plan, CampaignPlan):
        raw = plan.model_dump(mode="json")
        raw["tasks"][0]["model"]["version"] = "changed"
        changed = CampaignPlan.model_validate_json(json.dumps(raw))
    else:
        with pytest.raises(ValidationError):
            load_plan(paths[0])
        changed = plan.model_copy(update={"publish_dataset": True})
    before = paths[0].read_bytes()
    with pytest.raises(ValueError, match="hash mismatch"):
        save_plan(layout, changed)
    assert paths[0].read_bytes() == before


def test_published_components_can_share_a_dataset_version(tmp_path: Path) -> None:
    original = CampaignPlan.model_validate_json(
        json.dumps(payload(tmp_path / "annotation"))
    )
    raw = original.model_dump(mode="json")
    product = dict(raw["tasks"][0]["products"][0])
    product.update(product="pose", component="player_pose")
    raw["tasks"][0]["products"].append(product)
    plan = CampaignPlan.model_validate_json(json.dumps(raw))
    assert len(plan.tasks[0].products) == 2
    raw["tasks"][0]["products"][1]["component"] = "frames"
    with pytest.raises(ValidationError, match="destinations"):
        CampaignPlan.model_validate_json(json.dumps(raw))


def test_interrupted_publish_leaves_no_partial_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    plan = CampaignPlan.model_validate_json(json.dumps(payload(layout.root)))

    def fail_replace(source: str, destination: Path) -> None:
        raise OSError("injected before atomic publish")

    with monkeypatch.context() as context:
        context.setattr("src.tasks.base.annotation.plan.os.replace", fail_replace)
        with pytest.raises(OSError, match="injected"):
            save_plan(layout, plan)
    directory = layout.path("campaigns", plan.campaign_id)
    assert [p.name for p in directory.iterdir()] == ["plan.lock"]
    assert load_plan(save_plan(layout, plan)) == plan


def test_existing_plan_retains_bytes_hash_and_effort(tmp_path: Path) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    raw = payload(layout.root)
    raw["agent_effort"] = "high"
    original = CampaignPlan.model_validate_json(json.dumps(raw))
    path = layout.path("campaigns", original.campaign_id, "plan.json")
    path.parent.mkdir(parents=True)
    # Simulate a plan frozen before the operational decision was enforced.
    before = json.dumps(raw, indent=2).encode() + b"\n"
    path.write_bytes(before)
    inode = path.stat().st_ino
    assert load_plan(path, expected_digest=original.sha256) == original
    assert save_plan(layout, original) == path
    with pytest.raises(ValueError, match="hash mismatch"):
        save_plan(layout, original.model_copy(update={"agent_effort": "max"}))
    with pytest.raises(ValueError, match="user decision"):
        save_plan(layout, original.model_copy(update={"campaign_id": "new-campaign"}))
    assert path.stat().st_ino == inode
    assert hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(before).digest()
    assert path.read_bytes() == before

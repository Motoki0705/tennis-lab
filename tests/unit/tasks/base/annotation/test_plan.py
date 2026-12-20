from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.tasks.base.annotation.paths import AnnotationLayout
from src.tasks.base.annotation.plan import (
    CampaignPlan,
    CollectionCounts,
    load_plan,
    save_plan,
)
from src.tasks.base.annotation.worker_decision import load_worker_decision
from tests.support.tasks.base.annotation.plan_inputs import payload


def test_independent_collection_counts_and_strict_values() -> None:
    counts = CollectionCounts(channels=10, videos_per_channel=10, max_clips_per_video=5)
    assert (counts.videos, counts.max_clips) == (100, 500)
    with pytest.raises(ValidationError):
        CollectionCounts(channels=True, videos_per_channel=10, max_clips_per_video=5)
    with pytest.raises(ValidationError):
        CollectionCounts(channels=0, videos_per_channel=10, max_clips_per_video=5)


def test_preview_never_allows_adoption_and_production_requires_policy(
    tmp_path: Path,
) -> None:
    raw = payload(tmp_path / "annotation")
    plan = CampaignPlan.model_validate_json(json.dumps(raw))
    assert not plan.allows_adoption
    raw["phase"] = "production"
    with pytest.raises(ValidationError, match="review policies"):
        CampaignPlan.model_validate_json(json.dumps(raw))


def test_nested_values_are_immutable(tmp_path: Path) -> None:
    plan = CampaignPlan.model_validate_json(
        json.dumps(payload(tmp_path / "annotation"))
    )
    with pytest.raises(ValidationError):
        plan.tasks[0].model.version = "changed"
    assert isinstance(plan.resources.stages, tuple)


def test_plan_rejects_root_change_and_duplicate_json_keys(tmp_path: Path) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    raw = payload(tmp_path / "other")
    with pytest.raises(ValueError, match="root differs"):
        save_plan(layout, CampaignPlan.model_validate_json(json.dumps(raw)))
    path = tmp_path / "duplicate.json"
    path.write_text('{"campaign_id":"first","campaign_id":"second"}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_plan(path)


def test_pinned_input_tampering_prevents_plan_registration(tmp_path: Path) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    plan = CampaignPlan.model_validate_json(json.dumps(payload(layout.root)))
    artifact = tmp_path / "outputs/configs/policy.json"
    artifact.write_bytes(b"changed input")
    with pytest.raises(ValueError, match="input hash/size mismatch"):
        save_plan(layout, plan)
    assert not layout.root.exists()


def test_unknown_fields_and_overallocated_resources_fail(tmp_path: Path) -> None:
    plan = CampaignPlan.model_validate_json(
        json.dumps(payload(tmp_path / "annotation"))
    )
    raw = plan.model_dump(mode="json")
    raw["qa_required"] = True
    with pytest.raises(ValidationError):
        CampaignPlan.model_validate_json(json.dumps(raw))
    del raw["qa_required"]
    raw["resources"]["codex_workers"] = 25
    with pytest.raises(ValidationError, match="allocations"):
        CampaignPlan.model_validate_json(json.dumps(raw))


def test_new_plan_uses_recorded_worker_decision(tmp_path: Path) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    raw = payload(layout.root)
    decision = load_worker_decision()
    assert (decision.agent_model, decision.agent_effort) == ("gpt-6.1-sol", "max")
    assert decision.decided_on == "2026-10-16" and "#1233" in decision.source
    raw.update(agent_model=decision.agent_model, agent_effort=decision.agent_effort)
    plan = CampaignPlan.model_validate_json(json.dumps(raw))
    saved = load_plan(save_plan(layout, plan), expected_digest=plan.sha256)
    assert (saved.agent_model, saved.agent_effort) == ("gpt-6.1-sol", "max")


@pytest.mark.parametrize("phase", ["preview", "production", "benchmark"])
@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "ultra"])
def test_new_plan_rejects_undecided_effort_before_writes(
    tmp_path: Path, phase: str, effort: str
) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    raw = payload(layout.root)
    plan = CampaignPlan.model_validate_json(json.dumps(raw))
    raw = plan.model_dump(mode="json")
    raw.update(phase=phase, agent_effort=effort)
    raw["tasks"][0]["review"] = {
        key: raw["selection"] for key in ("policy", "preview_evidence", "decision")
    }
    plan = CampaignPlan.model_validate_json(json.dumps(raw))
    with pytest.raises(ValueError, match="user decision.*gpt-6.1-sol/max"):
        save_plan(layout, plan)
    assert not layout.root.exists()


@pytest.mark.parametrize("field", ["agent_model", "agent_effort"])
def test_plan_requires_explicit_worker_values(tmp_path: Path, field: str) -> None:
    raw = payload(tmp_path / "annotation")
    del raw[field]
    with pytest.raises(ValidationError, match=field):
        CampaignPlan.model_validate_json(json.dumps(raw))


def test_new_plan_rejects_undecided_model_even_after_unvalidated_copy(
    tmp_path: Path,
) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    plan = CampaignPlan.model_validate_json(json.dumps(payload(layout.root)))
    plan = plan.model_copy(update={"agent_model": "unapproved-model"})
    with pytest.raises(ValidationError, match="agent_model"):
        save_plan(layout, plan)
    assert not layout.root.exists()


@pytest.mark.parametrize("damage", ["missing", "malformed", "incomplete"])
def test_new_plan_never_falls_back_when_decision_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    layout = AnnotationLayout.testing(tmp_path / "annotation")
    plan = CampaignPlan.model_validate_json(json.dumps(payload(layout.root)))
    path = tmp_path / "decision.toml"
    if damage != "missing":
        path.write_text("[" if damage == "malformed" else 'agent_effort = "max"')
    monkeypatch.setattr("src.tasks.base.annotation.worker_decision.DECISION_PATH", path)
    with pytest.raises((FileNotFoundError, ValueError)):
        save_plan(layout, plan)
    assert not layout.root.exists()

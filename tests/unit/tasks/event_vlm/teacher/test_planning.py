from pathlib import Path

import pytest

from src.tasks.event_vlm.schema import Candidate, Teacher
from src.tasks.event_vlm.teacher import planning
from src.tasks.event_vlm.teacher.planning import TrainInput, select_audit


def test_audit_quota_is_per_source_and_additive_to_mandatory_examples() -> None:
    candidates = {}
    drafts = {}

    def add(
        identifier: str,
        source: str,
        kind: str | None,
        subtype: str | None,
        *,
        conditioned: bool = False,
    ) -> None:
        candidates[identifier] = Candidate.model_construct(
            candidate_id=identifier, source=source
        )
        drafts[identifier] = Teacher.model_construct(
            status="no_event" if kind is None else "resolved",
            kind=kind,
            subtype=subtype,
            label_conditioned=conditioned,
        )

    for index in range(23):
        add(f"large-{index}", "oracle_gt", "bounce", "bounce")
    for index in range(2):
        add(f"conditioned-{index}", "oracle_gt", "bounce", "bounce", conditioned=True)
        add(f"small-{index}", "upstream_pred", "bounce", "bounce")
    for index in range(6):
        add(f"net-{index}", "upstream_pred", "net", "net_fault")
        add(f"minority-{index}", "oracle_gt", "shot", "volley_center")
        add(f"negative-{index}", "upstream_pred", None, None)

    plan = select_audit(candidates, drafts, 17)
    assert {(row["source"], row["kind_or_status"]) for row in plan} == {
        ("oracle_gt", "bounce"),
        ("upstream_pred", "bounce"),
        ("upstream_pred", "net"),
        ("oracle_gt", "shot"),
        ("upstream_pred", "no_event"),
    }
    by_source_class = {(row["source"], row["kind_or_status"]): row for row in plan}
    large = by_source_class["oracle_gt", "bounce"]
    assert large["mandatory"] == ["conditioned-0", "conditioned-1"]
    assert len(large["sampled"]) == 6
    assert all(key.startswith("large-") for key in large["sampled"])
    assert set(by_source_class["upstream_pred", "bounce"]["sampled"]) == {
        "small-0",
        "small-1",
    }
    for key in (
        ("upstream_pred", "net"),
        ("oracle_gt", "shot"),
        ("upstream_pred", "no_event"),
    ):
        group = by_source_class[key]
        assert len(group["mandatory"]) == 6 and group["sampled"] == []


def test_pilot_rejects_a_different_input_manifest(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pinned V4 short-windows-v2 manifest"):
        planning.load_pilot(tmp_path, "a" * 64)


def test_pilot_refuses_web_candidates() -> None:
    candidate = Candidate.model_construct(candidate_id="web", source="web_annotation")
    with pytest.raises(ValueError, match="requires V4 candidates"):
        planning.pilot_ids(TrainInput({"web": candidate}, {}, 2.0, 3.0))


def test_pilot_rejects_a_different_set_of_forty_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = [f"candidate-{index}" for index in range(40)]
    monkeypatch.setattr(planning, "select_pilot", lambda *args: other)
    with pytest.raises(ValueError, match="differs from the frozen V4 pilot"):
        planning.pilot_ids(TrainInput({}, {}, 2.0, 3.0))

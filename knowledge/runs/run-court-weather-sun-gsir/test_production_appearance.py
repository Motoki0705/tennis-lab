"""Check the S1 production stage boundaries and the generation gate on CPU."""

from pathlib import Path

import production_appearance as appearance
import pytest
from make_request import write_json
from run_gsir import sha256


def test_production_queue_keeps_all_fixed_stage_ranges() -> None:
    stages = appearance.frozen_stages(38_035, 10_000, 1_024)
    labels = list(stages)
    assert labels[5] == "bake-join"
    assert labels[11] == "qa"
    for span, size in ((labels[:5], 38_035), (labels[6:11], 10_000), (labels[12:], 1_024)):
        covered = [i for stage in span for i in range(stages[stage]["start"], stages[stage]["stop"])]
        assert covered == list(range(size))


@pytest.mark.parametrize("with_rejection", [False, True])
def test_generation_refuses_missing_or_failed_qa_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_rejection: bool,
) -> None:
    monkeypatch.setenv("TENNIS_RUN_ID", "fixture")
    plan = tmp_path / "plan.json"
    write_json(plan, {
        "schema": appearance.PLAN_SCHEMA,
        "launcher": [],
        "stages": appearance.frozen_stages(38_035, 10_000, 1_024),
    })
    plan_sha = sha256(plan)
    if with_rejection:
        write_json(tmp_path / "qa" / "qa-pass.json", {
            "schema": appearance.QA_RECEIPT_SCHEMA, "plan_sha256": plan_sha, "passed": False,
        })
    monkeypatch.setattr(appearance, "execute", lambda _: pytest.fail("Generation launched before QA passed"))

    with pytest.raises(ValueError, match="passing 32-view QA receipt|QA approval"):
        appearance.run_stage("render-0000", plan, plan_sha)
    assert not (tmp_path / "render-0000").exists()

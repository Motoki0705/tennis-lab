"""Check the S1 production stage boundaries and the generation gate on CPU."""

from pathlib import Path

import production_appearance as appearance
import publish_s1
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


def test_publication_requires_the_qa_material_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = {"stages": {"render-0000": {"stage": "relight"}}}
    jobs = {"render-0000": "queue-job.job"}
    ao = {"path": "ao.pt", "sha256": "a" * 64}
    qa_request = {"bake": ao, "material": {"path": "material.pt", "sha256": "b" * 64}}
    render_request = {"bake": ao, "material": {"path": "material.pt", "sha256": "c" * 64}}
    monkeypatch.setattr(publish_s1, "completed", lambda *_: ({"run_id": "queue-job"}, render_request))

    with pytest.raises(ValueError, match="material hash differs from the passing QA"):
        publish_s1.rendered_jpegs(tmp_path, plan, jobs, qa_request)


def test_reused_material_checkpoint_keeps_the_reference_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    label = "material-10000"
    checkpoint = tmp_path / "original" / label / "material.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"complete fitted checkpoint")
    retry = tmp_path / "retry"
    retry.mkdir()
    (retry / label).symlink_to(checkpoint.parent, target_is_directory=True)
    receipt = {"stage": "material", "output_files": {checkpoint.name: sha256(checkpoint)}}
    monkeypatch.setattr(appearance, "completed", lambda *_: (receipt, {"output": str(checkpoint)}))

    assert appearance.stage_file(retry, label, checkpoint.name, {}) == {
        "path": str(checkpoint), "sha256": sha256(checkpoint), "stage": "material",
    }

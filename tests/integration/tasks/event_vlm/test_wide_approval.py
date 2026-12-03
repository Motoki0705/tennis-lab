from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pytest

from src.tasks.event_vlm.domain_corpus import wide_review
from src.tasks.event_vlm.domain_corpus.evaluation_exclusion import file_hash
from src.tasks.event_vlm.domain_corpus.schemas import TrainingRow
from src.tasks.event_vlm.domain_corpus.wide_audit import STRATA, audit_draw, score_audit
from src.utils.io import load_json, write_json_atomic


def test_wide_approval_rejects_unchecked_personal_information_outside_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    version = tmp_path / "corpus"
    stage = version / "stage"
    work = stage / "review-acceptance"
    comparison = stage / "review-comparison"
    (version / "locks").mkdir(parents=True)
    rows = []
    for layer in STRATA:
        sport, language = layer.split(".")
        for index in range(87 if layer == "tennis.en" else 1):
            key = f"{layer}-{index}"
            rows.append(
                {
                    "id": key,
                    "group_id": key,
                    "sport": sport,
                    "language": language,
                    "disposition": "candidate",
                    "reason": "context_relevant",
                    "risks": [],
                    "split": "train",
                    "tokens": 2_000,
                }
            )
    population = stage / "population.json"
    write_json_atomic(
        population, {"sections": rows, "candidate_train_tokens": len(rows) * 2_000}
    )
    digest = file_hash(population)
    draw = audit_draw(rows, digest, "acceptance")
    sampled = draw["layers"]["tennis.en"]["sections"]["candidate"]
    (outside,) = {
        row["id"]
        for row in rows
        if row["language"] == "en" and row["sport"] == "tennis"
    } - sampled.keys()
    unchecked = "The server was born on 12 May 1990 and stands behind the baseline."
    candidate = TrainingRow(
        id=outside,
        source_ids=(outside,),
        text=unchecked,
        content_hash=sha256(unchecked.encode()).hexdigest(),
        sport="tennis",
        language="en",
        topic_path=("wide_text", "rules", "serve"),
        data_type="natural",
        quality_status="pending",
        split="train",
        license="CC BY 4.0",
        admission_layer="wide_text",
        audit_level="group_sampled",
    )
    write_json_atomic(stage / "pending-rows.json", [candidate.model_dump(mode="json")])

    def passing_verdicts(stage_draw):
        primary, recheck = {}, {}
        for layer in stage_draw["layers"].values():
            for group, sections in layer["sections"]["candidate"].items():
                for section in sections:
                    primary[section] = {"outcome": "pass", "findings": []}
                    if group in layer["recheck_groups"]:
                        recheck[section] = primary[section]
        return {"primary": primary, "recheck": recheck}

    verdicts = passing_verdicts(draw)
    assert outside not in verdicts["primary"]
    sampled_report = score_audit(draw, verdicts["primary"], verdicts["recheck"])
    assert sampled_report["accepted"]
    # Inject already-completed verdicts at the reuse boundary, without running workers.
    saved_judgments = comparison / "judgments.json"
    write_json_atomic(saved_judgments, verdicts)
    initial = audit_draw(rows, digest, "comparison")
    initial_verdicts = passing_verdicts(initial)
    initial_report = score_audit(
        initial, initial_verdicts["primary"], initial_verdicts["recheck"]
    )
    saved_report = comparison / "review-result.json"
    write_json_atomic(
        saved_report, initial_report | {"judgments_sha256": file_hash(saved_judgments)}
    )
    reuse = {
        "comparison_result_sha256": file_hash(saved_report),
        "ids": {role: list(items) for role, items in verdicts.items()},
    }
    monkeypatch.setattr(wide_review, "_reuse_comparison", lambda *_: reuse)
    monkeypatch.setattr(wide_review, "_registration", lambda *_: ("a" * 40, reuse))

    draw_path = stage / "audit-acceptance-draw.json"
    write_json_atomic(draw_path, draw)
    plan = work / "review-plan.json"
    work.mkdir(mode=0o700)
    (work / "prompt.txt").write_text("offline test\n")
    (work / "response-schema.json").write_text("{}\n")
    write_json_atomic(
        plan,
        {
            "stage": "acceptance",
            "draw_sha256": file_hash(draw_path),
            "population_sha256": digest,
            "reuse": reuse,
            "batches": [],
            "prompt_sha256": file_hash(work / "prompt.txt"),
            "response_schema_sha256": file_hash(work / "response-schema.json"),
            "runner_config_sha256": file_hash(
                wide_review.PROJECT_ROOT / ".agents/ops/lib/agents.conf"
            ),
        },
    )
    with pytest.raises(
        ValueError, match="gate for unnecessary personal information is unavailable"
    ):
        wide_review.run_review(plan, work / "registration.json", draw_path, 1)
    assert not (work / "approved-pilot-rows.json").exists()
    assert not (work / "review-result.json").exists()
    assert load_json(work / "judgments.json") == verdicts

    write_json_atomic(
        work / "review-result.json",
        sampled_report | {"review_plan_sha256": file_hash(plan)},
    )
    with pytest.raises(
        ValueError, match="gate for unnecessary personal information is unavailable"
    ):
        wide_review.run_review(plan, work / "registration.json", draw_path, 1)

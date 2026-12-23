from __future__ import annotations

import json
import subprocess
import sys

import pytest

from src.tasks.annotation.configuration import (
    Configuration,
    configure,
)
from src.tasks.base.annotation.artifacts import (
    read_document,
    write_asset,
    write_document,
)
from src.tasks.base.annotation.contracts import ArtifactRef
from src.tasks.base.annotation.plan import (
    CampaignPlan,
    CollectionCounts,
)
from src.utils.paths import PROJECT_ROOT
from tests.support.tasks.annotation_configuration import Example
from tests.support.tasks.annotation_configuration import example as example


def test_cli_schema_and_configuration_round_trip(example: Example) -> None:
    # Follow the parent skill: read the operational decision, then configure.
    decision_result = subprocess.run(
        [sys.executable, "-m", "src.tasks.annotation", "worker-decision"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    decision = json.loads(decision_result.stdout)
    assert decision["decided_on"] == "2026-10-16" and "#1233" in decision["source"]
    raw = example.configuration.model_dump(mode="json")
    for field in ("agent_model", "agent_effort"):
        raw["plan"][field] = decision[field]
    configured = Configuration.model_validate_json(json.dumps(raw))
    schema = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.tasks.annotation",
            "schema",
            "--type",
            "configuration",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    document = json.loads(schema.stdout)
    assert set(document["required"]) == {"plan", "budget", "runtime"}
    assert document["properties"]["budget"]["discriminator"]["propertyName"] == "action"
    request = write_document(
        example.layout,
        example.layout.path("campaigns", "inputs", "configure.json"),
        configured,
    )
    command = [
        sys.executable,
        "-m",
        "src.tasks.annotation",
        "configure",
        "--configuration",
        str(example.layout.artifact_path(request)),
        "--sha256",
        request.digest,
        "--test-root",
        str(example.layout.root),
    ]
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    result = ArtifactRef.model_validate(json.loads(completed.stdout))
    receipt = example.receipt(result)
    saved_plan = read_document(example.layout, receipt.plan, CampaignPlan)
    assert (saved_plan.agent_model, saved_plan.agent_effort) == ("gpt-6.1-sol", "max")
    assert (
        read_document(example.layout, receipt.request, Configuration)
        == example.configuration
    )
    assert configure(example.layout, example.configuration) == result
    assert not (example.layout.repository / ".training_queue").exists()

    from src.tasks.annotation.reporting import WorkflowReport

    report_command = [
        sys.executable,
        "-m",
        "src.tasks.annotation",
        "report",
        "--runtime",
        str(example.layout.artifact_path(receipt.runtime)),
        "--sha256",
        receipt.runtime.digest,
        "--test-root",
        str(example.layout.root),
    ]
    report_result = subprocess.run(
        report_command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    report_ref = ArtifactRef.model_validate(json.loads(report_result.stdout))
    report = read_document(example.layout, report_ref, WorkflowReport)
    assert report.runtime == receipt.runtime
    assert report.progress["annotation"]["complete"] is False
    assert report.progress["annotation"]["products"][0]["status"] == "pending"
    repeated = subprocess.run(
        report_command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert json.loads(repeated.stdout) == report_ref.model_dump(mode="json")
    assert not (example.layout.repository / ".training_queue").exists()


@pytest.mark.parametrize("name,counts", [("one", (1, 2, 3)), ("another", (3, 4, 2))])
def test_cli_plans_other_campaign_counts_without_source_changes(
    example: Example, name: str, counts: tuple[int, int, int]
) -> None:
    configured = example.configuration.model_copy(
        update={
            "plan": example.configuration.plan.model_copy(
                update={
                    "campaign_id": name,
                    "counts": CollectionCounts(
                        channels=counts[0],
                        videos_per_channel=counts[1],
                        max_clips_per_video=counts[2],
                    ),
                }
            )
        }
    )
    request = write_document(
        example.layout,
        example.layout.path("campaigns", "inputs", name + ".json"),
        configured,
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.tasks.annotation",
            "configure",
            "--configuration",
            str(example.layout.artifact_path(request)),
            "--sha256",
            request.digest,
            "--test-root",
            str(example.layout.root),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    receipt = example.receipt(ArtifactRef.model_validate(json.loads(result.stdout)))
    plan = read_document(example.layout, receipt.plan, CampaignPlan)
    assert plan.campaign_id == name
    assert (plan.counts.videos, plan.counts.max_clips) == (
        counts[0] * counts[1],
        counts[0] * counts[1] * counts[2],
    )
    assert not (example.layout.repository / ".training_queue").exists()


@pytest.mark.parametrize(
    "field,value", [("agent_model", "other"), ("agent_effort", "high")]
)
def test_cli_rejects_undecided_worker_without_side_effects(
    example: Example, field: str, value: str
) -> None:
    raw = example.configuration.model_dump(mode="json")
    raw["plan"][field] = value
    request = write_asset(
        example.layout,
        example.layout.path("campaigns", "inputs", "invalid-configuration.json"),
        json.dumps(raw).encode(),
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.tasks.annotation",
            "configure",
            "--configuration",
            str(example.layout.artifact_path(request)),
            "--sha256",
            request.digest,
            "--test-root",
            str(example.layout.root),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode != 0
    assert "agent_model" in result.stderr or "user decision" in result.stderr
    assert not example.layout.path("resources").exists()
    assert not example.layout.path(
        "campaigns", example.configuration.plan.campaign_id
    ).exists()
    assert not example.layout.registry.exists()

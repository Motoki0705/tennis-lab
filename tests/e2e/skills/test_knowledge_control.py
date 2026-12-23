"""End-to-end checks for the knowledge-control registration entry point."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.utils.training_queue import CEILING, RETENTION_NS

ROOT = Path(__file__).resolve().parents[3]
REGISTER_SCRIPT = ROOT / ".agents/skills/knowledge-control/scripts/kg_register.py"


def seed_registry(base: Path, *tasks: str) -> None:
    """Write the registry an isolated library needs: tasks, relation types, no deployments."""
    registry = base / "registry"
    registry.mkdir(parents=True, exist_ok=True)
    path = registry / "tasks.yaml"
    entries = yaml.safe_load(path.read_text())["tasks"] if path.exists() else {}
    for task in tasks:
        entries.setdefault(task, {"status": "active", "note": "isolated test topic"})
    path.write_text(yaml.safe_dump({"schema_version": 1, "tasks": entries}, allow_unicode=True))
    shutil.copyfile(ROOT / "knowledge/registry/relations.yaml", registry / "relations.yaml")
    if not (registry / "deployments.yaml").exists():
        (registry / "deployments.yaml").write_text("schema_version: 1\nconfigs: []\ndeployments: []\n")


def test_register_promotes_headline_and_diagnostic_metric_artifacts(
    tmp_path: Path,
) -> None:
    repro_dir = tmp_path / "repro" / "job-register-metrics"
    predictions_dir = repro_dir / "predictions"
    predictions_dir.mkdir(parents=True)
    run_metadata = {
        "name": "register_metrics",
        "provider": "codex",
        "issue": "533",
        "command": "python -m train model=baseline loss=mse data=fixture",
        "resource": "half",
        "logical_gpu_slot": "1",
        "untracked_files": 1,
    }
    for name in ("untracked.json", "untracked.tar.gz"):
        (repro_dir / name).write_text("private work in progress")
    (repro_dir / "run.json").write_text(
        json.dumps(run_metadata),
        encoding="utf-8",
    )
    repro_script = "export TENNIS_GPU_RESOURCE=half\nexport TENNIS_GPU_SLOT=1\n"
    (repro_dir / "repro.sh").write_text(repro_script, encoding="utf-8")
    (predictions_dir / "pred_test.npz").write_bytes(b"prediction-fixture")
    headline_metrics = {"position_error_m": 0.25, "angular_error_deg": 4.5}
    diagnostic_metrics = {"x_error_m": 0.1, "loss_position": 0.02}
    (predictions_dir / "metrics.json").write_text(
        json.dumps(headline_metrics),
        encoding="utf-8",
    )
    (predictions_dir / "diagnostic_metrics.json").write_text(
        json.dumps(diagnostic_metrics),
        encoding="utf-8",
    )
    tested = {"checkpoint": None, "completed_epochs": 100, "optimizer_steps": 5000}
    (predictions_dir / "test_weights.json").write_text(json.dumps(tested))

    knowledge_dir = tmp_path / "knowledge"
    seed_registry(knowledge_dir, "plcs")
    registered = subprocess.run(
        [
            sys.executable,
            str(REGISTER_SCRIPT),
            "--task",
            "plcs",
            "--repro-dir",
            str(repro_dir),
            "--id",
            "run-register-metrics",
        ],
        cwd=ROOT,
        env={**os.environ, "KNOWLEDGE_DIR": str(knowledge_dir)},
        check=True,
        capture_output=True,
        text=True,
    )

    promoted_dir = knowledge_dir / "runs" / "run-register-metrics"
    assert json.loads((promoted_dir / "run.json").read_text(encoding="utf-8")) == (
        run_metadata
    )
    assert (promoted_dir / "repro.sh").read_text(encoding="utf-8") == repro_script
    assert not (promoted_dir / "pred_test.npz").exists()
    # knowledge/ is public; the person who registers decides about these files.
    assert not list(promoted_dir.glob("untracked*"))
    assert str(repro_dir / "untracked.json") in registered.stdout
    assert (predictions_dir / "pred_test.npz").read_bytes() == b"prediction-fixture"
    assert json.loads((promoted_dir / "metrics.json").read_text(encoding="utf-8")) == (
        headline_metrics
    )
    assert (
        json.loads(
            (promoted_dir / "diagnostic_metrics.json").read_text(encoding="utf-8")
        )
        == diagnostic_metrics
    )
    assert json.loads((promoted_dir / "test_weights.json").read_text()) == tested

    node_text = (
        knowledge_dir / "nodes" / "plcs" / "000001-run-register-metrics.md"
    ).read_text(encoding="utf-8")
    frontmatter = yaml.safe_load(node_text.split("---", maxsplit=2)[1])
    assert frontmatter["metrics"] == headline_metrics
    assert "predictions" not in frontmatter["artifacts"]
    assert not set(diagnostic_metrics) & set(frontmatter["metrics"])
    assert "最後の重み（100 epoch、5000 step）" in node_text


@pytest.mark.parametrize(
    ("saved", "recorded", "message"),
    [
        (
            '{"position_error_m": 0.25, "reprojection_rmse_px": null}',
            {"position_error_m": 0.25},
            "not recorded (undefined in metrics.json): reprojection_rmse_px",
        ),
        ('{"position_error_m": 0.2', None, "unreadable metrics"),
        ('{"position_error_m": "unknown"}', None, "unreadable metrics"),
    ],
    ids=["undefined", "truncated", "not_a_number"],
)
def test_register_never_replaces_saved_metrics_by_the_log(
    tmp_path: Path, saved: str, recorded: dict[str, float] | None, message: str
) -> None:
    queue = tmp_path / "queue"
    repro = queue / "repro" / "job"
    (repro / "predictions").mkdir(parents=True)
    (repro / "run.json").write_text('{"name": "partial"}')
    (repro / "predictions/metrics.json").write_text(saved)
    (queue / "logs").mkdir()
    (queue / "logs/job.log").write_text("│ test/position_error_m │ 9.0 │\n")
    knowledge = tmp_path / "knowledge"
    seed_registry(knowledge, "plcs")

    registered = subprocess.run(
        [
            sys.executable,
            str(REGISTER_SCRIPT),
            *("--task", "plcs", "--repro-dir", str(repro), "--id", "run-partial"),
        ],
        cwd=ROOT,
        env={
            **os.environ,
            "KNOWLEDGE_DIR": str(knowledge),
            "TRAINING_QUEUE_DIR": str(queue),
        },
        capture_output=True,
        text=True,
    )

    assert message in registered.stdout + registered.stderr
    node = knowledge / "nodes/plcs/000001-run-partial.md"
    if recorded is None:
        assert registered.returncode == 2
        assert not node.exists()
    else:
        assert registered.returncode == 0, registered.stderr
        frontmatter = yaml.safe_load(node.read_text().split("---", maxsplit=2)[1])
        assert frontmatter["metrics"] == recorded


@pytest.mark.parametrize("expired", [False, True])
def test_named_registration_selects_latest_across_new_legacy_and_expired_history(
    tmp_path: Path,
    expired: bool,
) -> None:
    queue, knowledge = tmp_path / "queue", tmp_path / "knowledge"
    timestamp = 1_792_368_000_000_000_000
    name = "same_name"
    stems = [
        f"{timestamp - 1}_1_{name}",
        f"0-{CEILING - timestamp:019d}_2026-10-19T00-00-00-000000000Z_2_{name}",
        f"0-{CEILING - timestamp - 1:019d}_2026-10-19T00-00-00-000000001Z_3_{name}",
    ]
    for index, stem in enumerate(stems):
        job = queue / "cancelled" / f"{stem}.job"
        job.parent.mkdir(parents=True, exist_ok=True)
        job.write_text(
            f"# name: {name}\npython -m train model=baseline loss=mse data=fixture\n"
        )
        log = queue / "logs" / f"{stem}.log"
        log.parent.mkdir(exist_ok=True)
        log.write_text(f"| test/selected | {index} |\n")
        repro = queue / "repro" / stem
        (repro / "predictions").mkdir(parents=True)
        (repro / "run.json").write_text(
            json.dumps(
                dict(
                    name=name,
                    command="python -m train model=baseline",
                    provider="codex",
                    marker=index,
                )
            )
        )
        (repro / "predictions/metrics.json").write_text(
            json.dumps(dict(selected=index))
        )
    if expired:
        (queue / "cancelled" / f"{stems[-1]}.job").unlink()
        (queue / "logs" / f"{stems[-1]}.log").unlink()
        completion = queue / "control/completions" / f"{stems[-1]}.json"
        completion.parent.mkdir(parents=True)
        completion.write_text(
            json.dumps(
                dict(
                    version=1,
                    job=stems[-1] + ".job",
                    state="cancelled",
                    finished_at_ns=timestamp,
                    retention_started_at_ns=timestamp,
                    time_source="recorded",
                    expired_at_ns=timestamp + RETENTION_NS + 1,
                )
            )
        )
    seed_registry(knowledge, "plcs")
    environment = {
        **os.environ,
        "KNOWLEDGE_DIR": str(knowledge),
        "TRAINING_QUEUE_DIR": str(queue),
    }
    subprocess.run(
        [sys.executable, str(REGISTER_SCRIPT), name, "--task", "plcs"],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    node = next((knowledge / "nodes").rglob("*.md"))
    values = yaml.safe_load(node.read_text().split("---", 2)[1])
    assert values["metrics"] == {"selected": 2}
    assert (
        json.loads((knowledge / "runs/run-same-name/run.json").read_text())["marker"]
        == 2
    )
    if expired:
        assert "log" not in values["artifacts"]
    else:
        assert values["artifacts"]["log"].endswith(stems[-1] + ".log")
    from_log = subprocess.run(
        [
            sys.executable,
            str(REGISTER_SCRIPT.with_name("kg_from_run.py")),
            name,
            "--task",
            "plcs",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    if expired:
        assert from_log.returncode == 2
        assert "queue history expired" in from_log.stderr
    else:
        assert from_log.returncode == 0, from_log.stderr
        values = yaml.safe_load(from_log.stdout.split("---", 2)[1])
        assert values["status"] == "failed"
        assert values["metrics"] == {"selected": 2}


def test_log_only_import_reads_new_name_without_metadata_header(tmp_path: Path) -> None:
    job = (
        tmp_path
        / "cancelled/0-8207631999999999999_2026-10-19T00-00-00-000000000Z_2_readable_name.job"
    )
    job.parent.mkdir()
    job.write_text("python -m train model=fixture\n")
    result = subprocess.run(
        [
            sys.executable,
            str(REGISTER_SCRIPT.with_name("kg_from_run.py")),
            "--job",
            str(job),
            "--task",
            "plcs",
        ],
        cwd=tmp_path,
        env={**os.environ, "TRAINING_QUEUE_DIR": str(tmp_path)},
        check=True,
        capture_output=True,
        text=True,
    )
    values = yaml.safe_load(result.stdout.split("---", 2)[1])
    assert values["title"] == "readable_name"
    assert values["status"] == "failed"

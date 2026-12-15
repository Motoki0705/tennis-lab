"""CPU checks for the frozen edit publication, QA and job handoff."""

import argparse
import json
import shlex
import sys
from io import BytesIO
from types import SimpleNamespace

import enqueue
import production
import pytest
import resource_guard
from PIL import Image
from publish import write_variant
from readiness import (
    ANCHORS_SHA,
    QA_CHECKS,
    QA_NAME,
    QA_SCHEMA,
    QA_SHA_FIELD,
    check_ready,
)

from src.synthetic_data_generation.dataset.court.scale.core import (
    canonical_bytes,
    digest,
)
from src.utils.data.image_record_store import file_sha256

TRAIN_SHA = "1" * 64
VIEW_SHA = "2" * 64
A0_SHA = "3" * 64
FIT_JOB = "fixture-fit.job"
VAL_JOB = "fixture-val.job"
CONTROL_JOB = "fixture-control.job"


@pytest.fixture
def publication(tmp_path):
    root = tmp_path / "inputs/pool/appearance/W1"
    root.mkdir(parents=True)
    views = {
        "train": [
            {
                "sample_id": f"B00:{key:064x}",
                "camera": {"width": 1, "height": 1},
                "edit": {} if key % 2 == 0 else None,
                "a0_jpeg": {"sha256": A0_SHA},
                "sparse_row_sha256": f"{key:064x}",
            }
            for key in range(2048)
        ],
        "calibration": [
            {"base_sample_id": f"{key:064x}", "a0_jpeg": {"sha256": A0_SHA}}
            for key in range(2048, 2080)
        ],
    }
    jpeg = BytesIO()
    Image.new("RGB", (1, 1), (14, 34, 77)).save(jpeg, format="JPEG")
    edited = {row["sample_id"]: jpeg.getvalue() for row in views["train"][::2]}
    variant = write_variant(root, edited, TRAIN_SHA)
    qa = root / QA_NAME
    geometry = {
        "schema": QA_SCHEMA,
        "view_manifest_sha256": VIEW_SHA,
        "anchors_sha256": ANCHORS_SHA,
        "geometry_rule": {"name": "a0_court_stripes_v2"},
        "views": [
            {
                "base_sample_id": row["base_sample_id"],
                "a0_jpeg_sha256": A0_SHA,
                "vendor_sha256": "4" * 64,
                "image_error": None,
            }
            for row in views["calibration"]
        ],
        "passed": True,
        "checks": dict.fromkeys(QA_CHECKS, True),
        "unexpected_files": [],
        "invalid_images": [],
        "geometry": {
            "p95_px512": 2.0,
            "a0_anchors": 88,
            "paired": 84,
            "vendor_missing": 4,
        },
        "thresholds": {"max_p95_px512": 2.0, "max_vendor_missing": 4},
    }
    qa.write_bytes(canonical_bytes(geometry))
    edit_rgb = file_sha256(root / "jpeg" / f"{0:064x}.jpg")
    info = {
        "condition": "W1",
        "view_manifest_sha256": VIEW_SHA,
        "variant_sha256": file_sha256(variant),
        QA_SHA_FIELD: file_sha256(qa),
        "ordered_ids_sha256": digest([r["sample_id"] for r in views["train"]]),
        "ordered_sparse_rows_sha256": digest(
            [r["sparse_row_sha256"] for r in views["train"]]
        ),
        "ordered_jpeg_sha256": digest([edit_rgb, A0_SHA] * 1024),
        "images": 2048,
        "edits": 1024,
        "unchanged_images": 1024,
    }
    path = root / "publication.json"
    path.write_bytes(canonical_bytes(info))
    foundation = {
        "view_manifest_sha256": VIEW_SHA,
        "selection_files": {"train": {"sha256": TRAIN_SHA}},
    }
    return root, views, foundation, info


def run_gate(tmp_path, publication):
    _, views, foundation, info = publication
    check_ready(
        tmp_path / "inputs",
        "W1",
        views,
        foundation,
        info["variant_sha256"],
        info[QA_SHA_FIELD],
    )


def test_accepts_complete_publication_and_frozen_geometry(tmp_path, publication):
    run_gate(tmp_path, publication)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("missing_qa", "no-edit-qa"),
        ("qa_bytes", "QA receipt SHA-256 mismatch"),
        ("qa_failed", "QA did not pass"),
        ("qa_wrong_view", "32 frozen calibration views"),
        ("missing_variant", "variant.json"),
        ("variant_bytes", "variant SHA-256 mismatch"),
        ("wrong_edit_id", "ordered freeze of 1,024 edits"),
        ("edited_jpeg_bytes", "Appearance JPEG checksum mismatch"),
    ],
)
def test_gate_rejects_incomplete_or_changed_inputs(
    tmp_path, publication, fault, message
):
    root, _, _, info = publication
    qa = root / QA_NAME
    variant = root / "variant.json"
    if fault == "missing_qa":
        qa.unlink()
    elif fault == "qa_bytes":
        qa.write_bytes(qa.read_bytes() + b"\n")
    elif fault in {"qa_failed", "qa_wrong_view"}:
        report = json.loads(qa.read_bytes())
        if fault == "qa_failed":
            report["geometry"]["p95_px512"] = 2.01
        else:
            report["views"][0]["base_sample_id"] = "f" * 64
        qa.write_bytes(canonical_bytes(report))
        info[QA_SHA_FIELD] = file_sha256(qa)
    elif fault == "variant_bytes":
        variant.write_bytes(variant.read_bytes() + b"\n")
    elif fault == "missing_variant":
        variant.unlink()
    elif fault == "wrong_edit_id":
        doc = json.loads(variant.read_bytes())
        doc["replacements"][0]["sample_id"] = f"B00:{1:064x}"
        variant.write_bytes(canonical_bytes(doc))
        info["variant_sha256"] = file_sha256(variant)
    else:
        (root / "jpeg" / f"{0:064x}.jpg").write_bytes(b"changed")
    (root / "publication.json").write_bytes(canonical_bytes(info))

    with pytest.raises((FileNotFoundError, ValueError), match=message):
        run_gate(tmp_path, publication)


def test_submit_checks_first_and_chains_exact_fit_job(
    tmp_path, publication, monkeypatch
):
    root, *_ = publication
    queue = tmp_path / "queue"
    (queue / "control/completions").mkdir(parents=True)
    monkeypatch.setenv("TRAINING_QUEUE_DIR", str(queue))
    calls = []
    monkeypatch.setattr(
        production, "check_inputs", lambda args: run_gate(tmp_path, publication)
    )

    def record_call(args, stage, command):
        calls.append((stage, shlex.split(command)))
        return FIT_JOB if stage == "fit" else VAL_JOB

    monkeypatch.setattr(enqueue, "queue_add", record_call)
    args = argparse.Namespace(
        campaign=tmp_path,
        condition="W1",
        checkpoint_root=tmp_path,
        external_asset_root=tmp_path,
        queue=queue,
        session="fixture",
    )
    qa = root / QA_NAME
    saved = qa.read_bytes()
    qa.unlink()
    with pytest.raises(FileNotFoundError):
        enqueue.submit(args)
    assert calls == []

    qa.write_bytes(saved)
    assert enqueue.submit(args) == (FIT_JOB, VAL_JOB)
    assert [stage for stage, _ in calls] == ["fit", "val"]
    assert "--after-fit" not in calls[0][1]
    assert calls[1][1][-2:] == ["--after-fit", FIT_JOB]
    for stage, cmd in calls:
        assert "--four-worker-validation-probe" not in cmd
        assert cmd[cmd.index("--variant-sha256") + 1] == file_sha256(
            root / "variant.json"
        )
        assert cmd[cmd.index("--qa-sha256") + 1] == file_sha256(qa)
        assert cmd[cmd.index("--report") + 1].endswith(f"W1-s42-{stage}.json")


def test_submit_a0_reuses_serial_and_limits_the_exception_to_control(
    tmp_path, monkeypatch
):
    (tmp_path / "control/completions").mkdir(parents=True)
    monkeypatch.setenv("TRAINING_QUEUE_DIR", str(tmp_path))
    verified = []
    submitted = {}
    monkeypatch.setattr(
        enqueue, "read_memory_probe", lambda *args: verified.append(args[-2:])
    )
    monkeypatch.setattr(production, "check_sha", lambda *args: verified.append(args))
    monkeypatch.setattr(production, "check_inputs", lambda _: verified.append("inputs"))

    def add(args, stage, cmd):
        assert verified[0] == ("serial", enqueue.SERIAL_PROBE_JOB)
        assert verified[-1] == "inputs"
        submitted[stage] = shlex.split(cmd)
        return {"validation-control": CONTROL_JOB, "fit": FIT_JOB, "val": VAL_JOB}[
            stage
        ]

    monkeypatch.setattr(enqueue, "queue_add", add)
    args = argparse.Namespace(
        campaign=tmp_path,
        condition="A0",
        checkpoint_root=tmp_path,
        external_asset_root=tmp_path,
        queue=tmp_path,
        session="fixture",
        after_probes=None,
    )
    assert enqueue.submit(args) == (FIT_JOB, VAL_JOB)
    assert list(submitted) == ["validation-control", "fit", "val"]
    control = submitted["validation-control"]
    assert "--four-worker-validation-probe" in control
    assert (
        control[control.index(str(enqueue.SCRIPT / "val_memory_probe.py")) + 1]
        == "control"
    )
    assert submitted["fit"][-3:] == [
        "--after-probes",
        CONTROL_JOB,
        enqueue.SERIAL_PROBE_JOB,
    ]
    assert submitted["val"][-2:] == ["--after-fit", FIT_JOB]
    for stage in ("fit", "val"):
        assert "--four-worker-validation-probe" not in submitted[stage]
        assert "MemoryMax=10G" in submitted[stage]


def test_val_aborts_before_cuda_for_unsuccessful_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(production, "read_completion", lambda *_: {"state": "failed"})
    monkeypatch.setattr(production, "cuda_init", lambda: pytest.fail("GPU was started"))
    args = argparse.Namespace(queue=tmp_path, after_fit=FIT_JOB)
    with pytest.raises(ValueError, match="Required fit job did not succeed"):
        production.evaluate(args, tmp_path, tmp_path, [])


def test_compare_draws_with_a0_before_the_update(tmp_path):
    sample = "B00:" + A0_SHA
    batch = {"sample_id": [sample] * production.BATCH_SIZE}
    audit = production.FitAudit(0.0, {sample}, ({}, batch["sample_id"]), tmp_path, {})
    audit.on_train_batch_start(None, None, batch, 0)
    batch["sample_id"] = ["B00:" + TRAIN_SHA, *batch["sample_id"][1:]]
    with pytest.raises(ValueError, match="Draw order differs from A0"):
        audit.on_train_batch_start(None, None, batch, 0)


def test_resource_guard_stops_before_starting_over_vram(tmp_path, monkeypatch):
    (tmp_path / "memory.peak").write_text("1\n")
    monkeypatch.setattr(resource_guard, "scope_path", lambda: tmp_path)
    monkeypatch.setattr(
        resource_guard, "first_gpu_sample", lambda: ("gpu", 14 * resource_guard.GIB)
    )
    monkeypatch.setattr(
        resource_guard,
        "host_snapshot",
        lambda _: {"anon_bytes": 1, "file_mapped_bytes": 1, "processes": []},
    )
    monkeypatch.setenv("TENNIS_RUN_ID", FIT_JOB)
    report = tmp_path / "resources.json"
    unexpected = tmp_path / "started"
    with pytest.raises(RuntimeError, match="Shared resource limit exceeded"):
        resource_guard.run(
            report, [sys.executable, "-c", f"open({str(unexpected)!r}, 'w')"]
        )
    assert not unexpected.exists()
    assert json.loads(report.read_bytes())["job"] == FIT_JOB


def test_only_control_probe_can_run_with_9_gib_of_host_memory(tmp_path, monkeypatch):
    (tmp_path / "memory.peak").write_text("1\n")
    monkeypatch.setattr(resource_guard, "scope_path", lambda: tmp_path)
    monkeypatch.setattr(resource_guard, "first_gpu_sample", lambda: ("gpu", 0))
    monkeypatch.setattr(
        resource_guard,
        "GpuMemory",
        lambda _: SimpleNamespace(used_bytes=lambda: 0, close=lambda: None),
    )
    monkeypatch.setattr(
        resource_guard,
        "host_snapshot",
        lambda _: {
            "anon_bytes": 6 * resource_guard.GIB,
            "file_mapped_bytes": 3 * resource_guard.GIB,
            "processes": [],
        },
    )
    started = []

    def start(cmd):
        started.append(cmd)
        return SimpleNamespace(returncode=0, wait=lambda **_: 0)

    monkeypatch.setattr(resource_guard.subprocess, "Popen", start)
    monkeypatch.setenv("TENNIS_RUN_ID", CONTROL_JOB)
    production_command = [
        sys.executable,
        "-B",
        "-u",
        str(enqueue.SCRIPT / "production.py"),
        "fit",
    ]
    control = [
        sys.executable,
        "-B",
        "-u",
        str(enqueue.SCRIPT / "val_memory_probe.py"),
        "control",
    ]
    with pytest.raises(ValueError, match="only for the 4-worker validation probe"):
        resource_guard.run(
            tmp_path / "invalid.json",
            production_command,
            four_worker_validation_probe=True,
        )
    with pytest.raises(RuntimeError, match="Shared resource limit exceeded"):
        resource_guard.run(tmp_path / "production.json", production_command)
    report = tmp_path / "control.json"
    assert resource_guard.run(report, control, four_worker_validation_probe=True) == 0
    assert started == [control]
    assert (
        json.loads(report.read_bytes())["host_limit_bytes"] == 10 * resource_guard.GIB
    )


def test_gpu_monitor_finds_wsl_binary_when_queue_path_omits_it(tmp_path, monkeypatch):
    driver_bin = tmp_path / "wsl"
    driver_bin.mkdir()
    binary = driver_bin / "nvidia-smi"
    binary.write_text("#!/bin/sh\nprintf '%s\\n' 'GPU-fixture, 128'\n")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(resource_guard, "WSL_DRIVER_BIN", str(driver_bin))

    assert resource_guard.nvidia_smi_binary() == str(binary)
    assert resource_guard.first_gpu_sample() == ("GPU-fixture", 128 * 1024**2)

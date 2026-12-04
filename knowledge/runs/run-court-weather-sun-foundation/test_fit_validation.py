"""CPU regressions for validation batching and interruption-safe fit evidence."""

import json
from types import SimpleNamespace

import fit_validation
import production
import pytest
import torch
from fit_validation import FitValidationDataModule
from resource_guard import CONTROL_PROBE_HOST_LIMIT, GIB, GPU_LIMIT
from val_memory_probe import batch_sha256

from src.tasks.base.data.loader_state import LoaderRNGDataModule
from src.tasks.court_detection.data.contracts import (
    CourtTargetBundleSpec,
    CourtTargetSpec,
)
from src.tasks.court_detection.data.datamodule import CourtDetectionDataModule
from src.utils.data.image_record_store import file_sha256


def test_fit_validation_changes_workers_and_preserves_collated_batches():
    data = FitValidationDataModule.__new__(FitValidationDataModule)
    LoaderRNGDataModule.__init__(data, loader_seed=42)
    data.num_workers = 4
    data.pin_memory = False
    data.batch_size = 2
    data.pose_variant = False
    data.target_bundle_spec = CourtTargetBundleSpec(
        {"line": CourtTargetSpec("line", "fixture", 1, ("line",), torch.float32, False)}
    )
    data.val_dataset = [
        {
            "image": torch.full((3, height, 7), float(index)),
            "targets": {"line": torch.zeros((1, height, 7))},
            "image_size": torch.tensor([height, 7]),
            "sample_id": str(index),
            "metadata": {"source_kind": source},
        }
        for index, (height, source) in enumerate(
            [
                (5, "synthetic_court"),
                (9, "tennis_court_detector"),
                (7, "tennis_court_detector"),
            ]
        )
    ]
    control = CourtDetectionDataModule.val_dataloader(data)
    serial = data.val_dataloader()
    assert control.num_workers == data.num_workers == 4
    assert serial.num_workers == 0
    control_state = data.loader_generator("val").get_state()
    expected = [batch_sha256(batch) for batch in control]
    data.loader_generator("val").set_state(control_state)
    actual = [batch_sha256(batch) for batch in serial]
    assert len(actual) == 2
    assert actual == expected


def test_checkpoint_audit_survives_before_validation(tmp_path, monkeypatch):
    identity = {"job": "fixture.job", "condition": "A0"}
    initial = {"backbone": "a" * 64, "downstream": "b" * 64}
    sample_id = "B00:" + "a" * 64

    def initialize(audit, trainer, pl_module):
        audit.initial_weights = initial

    monkeypatch.setattr(production.Timings, "on_train_start", initialize)
    audit = production.FitAudit(0.0, {sample_id}, None, tmp_path, identity)
    audit.on_train_start(SimpleNamespace(global_step=0), None)
    start = json.loads((tmp_path / "fit-start.json").read_bytes())
    assert start["job"] == identity["job"]
    assert start["initial_weight_sha256"] == initial
    assert start["train_draws"] == 0

    audit.train_draws = [sample_id] * (production.UPDATES * production.BATCH_SIZE)
    checkpoint = tmp_path / production.CHECKPOINT
    checkpoint.write_bytes(b"test checkpoint")
    audit.checkpoint_written({"path": str(checkpoint), "step": production.UPDATES})
    receipt = json.loads((tmp_path / "fit-checkpoint.json").read_bytes())
    assert receipt["checkpoint"]["sha256"] == file_sha256(checkpoint)
    assert receipt["initial_weight_sha256"] == initial
    assert receipt["ordered_train_draws_sha256"] == file_sha256(
        tmp_path / "train-draws.json"
    )
    assert receipt["train_draws"] == 9600
    assert not (tmp_path / "fit-receipt.json").exists()


def test_checkpoint_comparison_records_weight_mismatch(tmp_path, monkeypatch):
    earlier = (
        tmp_path / "runs/A0-s42/logs/version_0/checkpoints" / production.CHECKPOINT
    )
    earlier.parent.mkdir(parents=True)
    current = tmp_path / production.CHECKPOINT
    for path, weight in ((earlier, 1), (current, 2)):
        torch.save(
            {
                "global_step": production.UPDATES,
                "state_dict": {
                    "model.encoder.backbone.weight": torch.tensor([0]),
                    "model.decoder.weight": torch.tensor([weight]),
                },
            },
            path,
        )
    monkeypatch.setattr(production, "A0_PREVIOUS_SHA", file_sha256(earlier))
    result = production.compare_a0_checkpoints(
        tmp_path, {"path": str(current), "sha256": file_sha256(current)}
    )
    assert not result["checkpoint_bytes_match"]
    assert result["weight_hashes_match"] == {"backbone": True, "downstream": False}


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        (None, None),
        ("control_below_8_gib", None),
        ("control_limit", "control validation probe is outside its resource limits"),
        ("serial_limit", "serial validation probe is outside its resource limits"),
        ("wrong_guard", "Resource receipt does not identify the expected probe"),
        ("inputs", r'"validation_batch_sha256": \{"0":'),
        ("metrics", r'"val/loss": \[0.1, 0.2\]'),
        ("weights", '"model_weight_sha256"'),
        ("incomplete", "Incomplete validation memory probe"),
        ("serial_changed", "The frozen 0-worker probe receipts do not match"),
    ],
)
def test_memory_probes_gate_selection(tmp_path, monkeypatch, fault, error):
    monkeypatch.setattr(fit_validation, "read_completion", lambda *_: {"state": "done"})
    jobs = ["control.job", fit_validation.SERIAL_PROBE_JOB]
    for mode, job, workers, anon in (
        ("control", jobs[0], 4, 700),
        ("serial", jobs[1], 0, 500),
    ):
        tag = fit_validation.probe_tag(mode)
        path = tmp_path / "diagnostics" / tag / "probe.json"
        path.parent.mkdir(parents=True)
        trace = {
            "schema": fit_validation.PROBE_SCHEMA,
            "completed": not (fault == "incomplete" and mode == "control"),
            "job": job,
            "validation_workers": workers,
            "checkpoint_writer": fit_validation.CHECKPOINT_WRITER,
            "source_checkpoint_sha256": fit_validation.PROBE_CHECKPOINT_SHA,
            "model_weight_sha256": {
                "backbone": "a" * 64,
                "downstream": ("e" if fault == "weights" and mode == "serial" else "b")
                * 64,
            },
            "validation_batch_sha256": [
                ("e" if fault == "inputs" and mode == "serial" else "d") * 64
            ]
            * fit_validation.PROBE_BATCHES,
            "snapshots": {
                "validation_start": {"anon_bytes": anon, "file_mapped_bytes": 200}
            },
            "metrics": {
                "val/loss": 0.2 if fault == "metrics" and mode == "serial" else 0.1
            },
        }
        path.write_text(json.dumps(trace))
        resources = tmp_path / "telemetry" / f"{tag}.json"
        resources.parent.mkdir(exist_ok=True)
        host_peak = 9 * GIB if mode == "control" else 7 * GIB
        host_peak = {
            ("control_limit", "control"): 11 * GIB,
            ("serial_limit", "serial"): 9 * GIB,
            ("control_below_8_gib", "control"): 7 * GIB,
        }.get((fault, mode), host_peak)
        telemetry = {
            "job": job,
            "exit_code": 0,
            "samples": 10,
            "peak_sampled_gpu_used_bytes": 1000,
            "peak_sampled_scope_anon_plus_mapped_bytes": host_peak,
            "peak_sampled_process_high_water_rss_bytes": 1000,
        }
        if mode == "control":
            telemetry["host_limit_bytes"] = (
                8 * GIB if fault == "wrong_guard" else CONTROL_PROBE_HOST_LIMIT
            )
            telemetry["gpu_limit_bytes"] = GPU_LIMIT
        resources.write_text(json.dumps(telemetry))
        if mode == "serial":
            monkeypatch.setattr(fit_validation, "SERIAL_PROBE_SHA", file_sha256(path))
            monkeypatch.setattr(
                fit_validation, "SERIAL_TELEMETRY_SHA", file_sha256(resources)
            )
            if fault == "serial_changed":
                path.write_text(path.read_text() + "\n")
    if error is not None:
        with pytest.raises(ValueError, match=error):
            fit_validation.check_memory_probes(tmp_path, tmp_path, jobs)
    else:
        result = fit_validation.check_memory_probes(tmp_path, tmp_path, jobs)
        assert result["serial_validation_peak_host_bytes"] == 700
        assert result["selected_validation_workers"] == 0
        assert result["serial_job"] == fit_validation.SERIAL_PROBE_JOB

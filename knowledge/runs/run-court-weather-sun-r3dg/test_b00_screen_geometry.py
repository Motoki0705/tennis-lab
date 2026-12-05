"""Check the screen-gradient geometry queue boundaries without initializing CUDA."""

import json

import plan_b00_screen_geometry as screen
import pytest
from plot_b00_density_diagnostic import pre_reset_rows


def write_json(path, value):
    path.write_text(json.dumps(value))


def completed_checkpoint(vendor, step, identity):
    path = screen.geometry_checkpoint(screen.output_root(vendor), step)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"complete checkpoint")
    receipt = {
        "stage": "geometry",
        "first_step": step - screen.SEGMENT + 1,
        "last_step": step,
        "checkpoint": str(path),
        "checkpoint_sha256": screen.sha(path),
        "frozen_sha256": "frozen geometry hash",
    }
    write_json(path.with_name("geometry-metrics.json"), receipt)
    write_json(path.with_name("geometry-settings.json"), {"identity": identity})
    return path, receipt


def test_queue_plan_links_all_stages_to_their_predecessors(tmp_path):
    jobs = screen.plan(tmp_path)
    fits = jobs[:-3]
    evaluation, trace, floor = jobs[-3:]
    assert [job["name"] for job in fits] == [
        f"geometry-{step:06d}" for step in range(9000, 30_001, 3000)
    ]
    assert fits[0]["depends_on"] == [
        str(screen.bootstrap(tmp_path).with_name("geometry-metrics.json"))
    ]
    assert all(
        second["depends_on"] == [first["receipt"]]
        for first, second in zip(fits, fits[1:], strict=False)
    )
    assert evaluation["depends_on"] == trace["depends_on"] == [fits[-1]["receipt"]]
    assert floor["depends_on"] == [fits[-1]["receipt"], trace["receipt"]]
    assert "MemoryMax=10G" in screen.queue_command(
        floor
    ) and "56m" in screen.queue_command(floor)
    assert not screen.output_root(tmp_path).exists()


def test_predecessor_requires_matching_identity_and_checkpoint_bytes(tmp_path):
    identity = {"optimization": {"densify_grad_normal_threshold": None}}
    path, receipt = completed_checkpoint(tmp_path, 9000, identity)
    assert screen.completed_geometry(path, 9000, identity) == receipt
    official = {"optimization": {"densify_grad_normal_threshold": 1e-8}}
    with pytest.raises(ValueError, match="completed screen-gradient geometry"):
        screen.completed_geometry(path, 9000, official)
    path.write_bytes(b"changed data")
    with pytest.raises(ValueError, match="completed screen-gradient geometry"):
        screen.completed_geometry(path, 9000, identity)


def test_floor_layer_uses_the_matching_trace_even_if_it_failed_qualification(
    tmp_path, monkeypatch
):
    identity = {"optimization": {"densify_grad_normal_threshold": None}}
    checkpoint, geometry = completed_checkpoint(tmp_path, 30_000, identity)
    request = tmp_path / "request.json"
    keys = ("scene_sha256", "lighting_sha256", "view_sha256", "receiver_plan_sha256")
    payload = {key: f"pinned-{key}" for key in keys}
    write_json(request, payload)
    trace = screen.output_root(tmp_path) / "direct-sun-v2/direct-sun.json"
    trace.parent.mkdir()
    verdict = {
        **payload,
        "schema": "r3dg_direct_sun_v2",
        "lights": [{}] * 8,
        "passed": False,
        "frozen_sha256": geometry["frozen_sha256"],
        "checkpoint_sha256": "wrong checkpoint",
    }
    write_json(trace, verdict)
    launched = []
    monkeypatch.setenv("TENNIS_RUN_ID", "test-queue-job")
    monkeypatch.setattr(
        screen.subprocess, "run", lambda args, *, check: launched.append(args)
    )
    with pytest.raises(FileNotFoundError, match=screen.FIT_RECEIPT):
        screen.execute_stage(tmp_path, request, "floor-layer", identity)
    write_json(
        checkpoint.with_name(screen.FIT_RECEIPT),
        screen.geometry_completion(checkpoint, geometry),
    )
    with pytest.raises(ValueError, match="matching completed eight-light trace"):
        screen.execute_stage(tmp_path, request, "floor-layer", identity)
    assert not launched
    write_json(trace, {**verdict, "checkpoint_sha256": geometry["checkpoint_sha256"]})
    screen.execute_stage(tmp_path, request, "floor-layer", identity)
    assert len(launched) == 1
    assert launched[0][-5:] == [
        "--checkpoint",
        str(checkpoint),
        "--checkpoint-sha256",
        geometry["checkpoint_sha256"],
        "--floor-layer",
    ]


def test_plot_requires_the_pinned_before_reset_checkpoint(tmp_path):
    identity = {
        "request_sha256": "frozen request",
        "capture_split_sha256": "frozen split",
    }
    manifest = {
        **identity,
        "step": 2000,
        "checkpoints": {"reference": {"sha256": "pre-reset"}},
    }
    write_json(tmp_path / "inputs.json", manifest)
    directory = tmp_path / "reference"
    directory.mkdir()
    path = directory / "capture-psnr.json"
    row = {
        "step": 2000,
        "optimization": {"percent_dense": 0.001},
        "checkpoint_sha256": "pre-reset",
    }
    report = {**identity, "schema": "r3dg_b00_capture_psnr_v1", "checkpoints": [row]}
    write_json(path, report)
    metrics = directory / "capture-psnr-metrics.json"
    write_json(metrics, {"receipt_sha256": screen.sha(path)})
    groups = {"reference": [{"step": 3000, "optimization": row["optimization"]}]}
    assert pre_reset_rows(tmp_path, identity, groups) == {"reference": row}
    row["checkpoint_sha256"] = "unrelated checkpoint"
    write_json(path, report)
    write_json(metrics, {"receipt_sha256": screen.sha(path)})
    with pytest.raises(ValueError, match="Unexpected pre-reset settings"):
        pre_reset_rows(tmp_path, identity, groups)

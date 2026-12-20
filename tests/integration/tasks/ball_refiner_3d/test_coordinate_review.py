"""Review scientific identity, compatibility, and inference HTTP boundaries."""

import json
import shutil

import numpy as np
import pytest
import torch

from src.tasks.ball_refiner_3d.visualization.dataset_review.artifacts import (
    sha256,
)
from src.tasks.ball_refiner_3d.visualization.dataset_review.contracts import (
    ReviewRequest,
)
from src.tasks.ball_refiner_3d.visualization.dataset_review.prepare import (
    prepare_saved_predictions,
)
from src.tasks.ball_refiner_3d.visualization.dataset_review.service import ReviewService
from src.tasks.base.visualization.inference_queue import execute_request
from tests.support.tasks.refiner_review import review as review


def test_checkpoint_suggestions_are_compatible_and_validation_selected(review):
    service, request = review
    catalog = service.catalog()
    assert len(catalog["checkpoints"]) == 6
    selected = [p for p in catalog["checkpoints"] if p["recommended"]]
    assert [(p["run_name"], p["method"], p["filename"]) for p in selected] == [
        ("3d-regression/run", "regression", "best.ckpt")
    ]
    torch.save({"legacy": True}, service.outputs_root / "legacy.ckpt")
    excluded = [
        p for p in service.catalog(refresh=True)["checkpoints"] if not p["compatible"]
    ]
    assert len(excluded) == 1 and "形式" in excluded[0]["reason"]
    with pytest.raises(ValueError, match="カタログ"):
        service.preview(
            request.model_copy(update={"checkpoint_3d": "../../outside.ckpt"})
        )


def test_saved_and_real_cpu_inference_share_exact_inputs_and_all_frames(review):
    service, request = review
    saved, live = service.saved(request), service.infer(request)
    assert saved["input_sha256"] == live["input_sha256"]
    for dim in (3,):
        a, b = (
            np.asarray(saved["scene"][f"prediction_{dim}d"]),
            np.asarray(live["scene"][f"prediction_{dim}d"]),
        )
        np.testing.assert_allclose(a, b, atol=1e-5)
        assert a.shape == np.asarray(saved["scene"][f"gt_{dim}d"]).shape
    np.testing.assert_allclose(
        saved["scene"]["event_probability"],
        live["scene"]["event_probability"],
        atol=1e-6,
    )
    assert live["scene"]["event_classes"] == ["shot", "bounce", "net"]
    assert np.asarray(live["scene"]["event_probability"]).shape == (96, 3)
    assert np.asarray(live["scene"]["event_target"])[
        [15, 45, 85], [0, 1, 0]
    ].tolist() == [
        1.0,
        1.0,
        1.0,
    ]
    observed = ~np.asarray(live["scene"]["missing_3d"])
    assert not np.allclose(
        np.asarray(live["scene"]["prediction_3d"])[observed],
        np.asarray(live["scene"]["input_3d"])[observed],
    )
    assert live["scene"]["metrics"]["prediction"]["all"]["count"] == 96
    # A coordinate-only model has no physics series or predicted parameters.
    assert live["scene"]["integrated_3d"] is None
    assert live["scene"]["segments"]["predicted"] is None
    assert live["scene"]["physics"]["predicted"] is None
    assert set(live["scene"]["metrics"]) == {"prediction", "linear"}


def test_flow_is_single_seeded_reproducible_trajectory(review):
    service, request = review
    flow = next(
        item.info["id"]
        for item in service.checkpoints.entries.values()
        if item.info["method"] == "flow" and item.info["filename"] == "best.ckpt"
    )
    request = request.model_copy(update={"checkpoint_3d": flow})
    first, second = service.infer(request), service.infer(request)
    np.testing.assert_array_equal(
        first["scene"]["prediction_3d"], second["scene"]["prediction_3d"]
    )
    other = service.infer(
        request.model_copy(update={"flow_seed": request.flow_seed + 1})
    )
    assert first["input_sha256"] == other["input_sha256"]
    assert not np.array_equal(
        first["scene"]["prediction_3d"], other["scene"]["prediction_3d"]
    )


def test_noise_switch_does_not_move_event_gaps_and_clean_3d_is_triangulated(review):
    service, request = review
    original = service.preview(request)
    no_noise = service.preview(request.model_copy(update={"noise_enabled": False}))
    np.testing.assert_array_equal(
        original["scene"]["event_missing"], no_noise["scene"]["event_missing"]
    )
    assert original["scene"]["intervals"] == no_noise["scene"]["intervals"]
    assert no_noise["scene"]["audit"]["noise_p95_px"] == 0
    clean = service.preview(
        request.model_copy(update={"noise_enabled": False, "missing_enabled": False})
    )
    assert not np.asarray(clean["scene"]["missing_3d"]).any()
    np.testing.assert_allclose(
        clean["scene"]["input_3d"], clean["scene"]["gt_3d"], atol=1e-4
    )
    assert not np.allclose(original["scene"]["input_3d"], clean["scene"]["input_3d"])
    assert service.preview(request)["input_sha256"] == original["input_sha256"]


@pytest.mark.parametrize(
    "change",
    [
        {"augmentation_seed": 1},
        {"flow_seed": 1},
        {"noise_enabled": False},
        {"rally": "rally_000000"},
    ],
)
def test_saved_predictions_reject_different_conditions(review, change):
    service, request = review
    with pytest.raises(ValueError, match="保存済み"):
        service.saved(request.model_copy(update=change))


def test_mutated_dataset_or_checkpoint_cannot_reuse_stale_result(review):
    service, request = review
    checked = ReviewRequest.model_validate(service.saved(request)["request"])
    entry = service.checkpoints.entries[request.checkpoint_3d]
    with entry.path.open("ab") as file:
        file.write(b"changed")
    with pytest.raises(RuntimeError, match="checkpoint"):
        service.saved(checked)
    with (service.data_root / "rallies/rally_000002.npz").open("ab") as file:
        file.write(b"changed")
    with pytest.raises(RuntimeError, match="ラリー"):
        service.preview(request)


def test_replaced_checkpoint_with_same_step_cannot_adopt_old_predictions_after_refresh(
    review,
):
    service, request = review
    before = service.saved(request)
    entry = service.checkpoints.entries[request.checkpoint_3d]
    payload = torch.load(entry.path, weights_only=True, map_location="cpu")
    payload["model"]["output.1.bias"] += 0.5
    payload["validation_rmse"] = 123.0
    torch.save(payload, entry.path)
    service.catalog(refresh=True)
    changed = service.checkpoints.entries[request.checkpoint_3d]
    assert changed.info["step"] == entry.info["step"]
    assert changed.info["sha256"] != entry.info["sha256"]
    assert not changed.info["saved_available"]
    request = request.model_copy(
        update={"checkpoint_hashes": {"3": changed.info["sha256"]}}
    )
    with pytest.raises(ValueError, match="保存済み"):
        service.saved(request)
    restarted = ReviewService(
        service.data_root, service.outputs_root, service.checkpoints_root
    )
    with pytest.raises(ValueError, match="保存済み"):
        restarted.saved(request)
    after = service.infer(request)
    assert (
        np.max(
            np.abs(
                np.asarray(after["scene"]["prediction_3d"])
                - before["scene"]["prediction_3d"]
            )
        )
        > 1
    )


def test_prediction_bytes_and_receipt_are_checked_even_with_warm_array_cache(review):
    service, request = review
    service.saved(request)
    entry = service.checkpoints.entries[request.checkpoint_3d]
    with (entry.predictions / "pred_test.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="内容hash"):
        service.saved(request)
    assert not next(
        item
        for item in service.catalog(refresh=True)["checkpoints"]
        if item["id"] == request.checkpoint_3d
    )["saved_available"]


def test_legacy_predictions_require_fresh_evaluation_in_separate_review_cache(review):
    service, request = review
    entry = service.checkpoints.entries[request.checkpoint_3d]
    original = {path: sha256(path) for path in entry.run.rglob("*") if path.is_file()}
    shutil.rmtree(entry.predictions)
    service.catalog(refresh=True)
    assert not service.checkpoints.entries[request.checkpoint_3d].info[
        "saved_available"
    ]
    with pytest.raises(ValueError, match="保存済み"):
        service.saved(request)
    prepare_saved_predictions(service)
    saved, live = service.saved(request), service.infer(request)
    np.testing.assert_allclose(
        saved["scene"]["prediction_3d"], live["scene"]["prediction_3d"], atol=1e-5
    )
    assert original == {
        path: sha256(path) for path in entry.run.rglob("*") if path.is_file()
    }


def test_shared_queue_worker_dispatches_coordinate_review_contract(review):
    service, request = review
    result = json.loads(
        execute_request(
            {
                "task": "ball_refiner_3d",
                "service": {
                    "data_root": str(service.data_root),
                    "outputs_root": str(service.outputs_root),
                    "checkpoints_root": str(service.checkpoints_root),
                },
                "request": request.model_dump(),
            }
        )
    )
    assert result["source"] == "live" and result["scene"]["rally"] == request.rally
    assert result["scene"]["metrics"]["prediction"]["all"]["count"] == 96


def _physics_request(service, request):
    entry = next(
        item.info
        for item in service.checkpoints.entries.values()
        if item.info["physics_heads"] and item.info["filename"] == "best.ckpt"
    )
    return entry, request.model_copy(
        update={"checkpoint_3d": entry["id"], "checkpoint_hashes": {}}
    )


def test_physics_heads_show_integrated_flights_parameters_and_segments(review):
    service, request = review
    entry, request = _physics_request(service, request)
    assert entry["saved_available"]
    assert (
        "3d-regression-physics/run" in entry["label"] and "物理head" in entry["label"]
    )
    saved, live = service.saved(request), service.infer(request)
    assert saved["input_sha256"] == live["input_sha256"]
    # The saved bundle (evaluator) and the public predictor agree on every output.
    for key in ("prediction_3d", "integrated_3d", "integrated_truth_3d"):
        np.testing.assert_allclose(saved["scene"][key], live["scene"][key], atol=1e-4)
        assert np.asarray(saved["scene"][key]).shape == (96, 3)
    assert saved["scene"]["segments"] == live["scene"]["segments"]
    for key in ("predicted", "surface_probability"):
        np.testing.assert_allclose(
            saved["scene"]["physics"][key], live["scene"]["physics"][key], atol=1e-5
        )
    scene = live["scene"]
    truth = np.asarray(scene["segments"]["truth"])
    assert np.flatnonzero(np.diff(truth)).tolist() == [14, 44, 84]
    # Flights integrated under the true and the predicted segmentation differ
    # unless the predicted events happen to reproduce the true split.
    if scene["segments"]["predicted"] != scene["segments"]["truth"]:
        assert not np.allclose(scene["integrated_3d"], scene["integrated_truth_3d"])
    assert scene["physics"]["columns"] == [
        "wind_x_mps",
        "wind_y_mps",
        "k_drag",
        "k_magnus",
    ]
    np.testing.assert_allclose(scene["physics"]["truth"], [1.0, -0.5, 0.01, 0.001])
    assert scene["physics"]["surface"] == "hard"
    assert sum(scene["physics"]["surface_probability"]) == pytest.approx(1, abs=1e-5)
    assert set(scene["metrics"]) == {
        "linear",
        "prediction",
        "integrated",
        "integrated_truth",
    }
    kinematics = scene["metrics"]["integrated_truth"]["kinematics"]["all"]
    assert {"acceleration_rmse", "implausible_acceleration_rate", "jerk_ratio"} <= set(
        kinematics
    )
    observed = ~np.asarray(scene["missing_3d"])
    np.testing.assert_allclose(
        np.asarray(scene["linear_3d"])[observed],
        np.asarray(scene["input_3d"])[observed],
    )


def test_saved_physics_bundle_must_carry_physics_outputs(review):
    service, request = review
    entry, request = _physics_request(service, request)
    checkpoint = service.checkpoints.entries[entry["id"]]
    bundle = checkpoint.predictions
    with np.load(bundle / "pred_test.npz") as data:
        arrays = {key: data[key] for key in data.files if key != "integrated"}
    (bundle / "pred_test.npz").unlink()
    np.savez_compressed(bundle / "pred_test.npz", allow_pickle=False, **arrays)
    receipt = json.loads((bundle / "receipt.json").read_text())
    receipt["predictions_sha256"] = sha256(bundle / "pred_test.npz")
    (bundle / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="物理head"):
        service.saved(request)


def test_catalog_binds_saved_test_summary_to_checkpoint_and_dataset(review):
    service, request = review
    entry, _ = _physics_request(service, request)
    run = service.checkpoints.entries[entry["id"]].run
    assert entry["test_summary"] is None and "test評価" in entry["test_summary_reason"]
    (run / "predictions/metrics.json").write_text(
        json.dumps({"test_rmse_m": 0.5, "test_integrated_rmse_m": 1.5, "note": "x"})
    )
    report = {
        "checkpoint_sha256": entry["sha256"],
        "dataset_manifest_sha256": service.dataset.manifest_hash,
    }
    (run / "predictions/diagnostic_metrics.json").write_text(json.dumps(report))
    refreshed = next(
        item
        for item in service.catalog(refresh=True)["checkpoints"]
        if item["id"] == entry["id"]
    )
    assert refreshed["test_summary"] == {
        "test_rmse_m": 0.5,
        "test_integrated_rmse_m": 1.5,
    }
    (run / "predictions/diagnostic_metrics.json").write_text(
        json.dumps({**report, "checkpoint_sha256": "0" * 64})
    )
    refreshed = next(
        item
        for item in service.catalog(refresh=True)["checkpoints"]
        if item["id"] == entry["id"]
    )
    assert refreshed["test_summary"] is None
    assert "別のcheckpoint" in refreshed["test_summary_reason"]

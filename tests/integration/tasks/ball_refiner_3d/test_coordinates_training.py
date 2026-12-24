"""Real CPU BLCS -> shared storage -> train/checkpoint/test/inference roundtrip."""

import json
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from src.tasks.ball_refiner_3d.configuration.core import parse_section
from src.tasks.ball_refiner_3d.configuration.data import CorruptionConfig
from src.tasks.ball_refiner_3d.configuration.generation import (
    generation_config,
)
from src.tasks.ball_refiner_3d.data.dataset import SharedDataset
from src.tasks.ball_refiner_3d.data.preprocessing import prepare
from src.tasks.ball_refiner_3d.evaluation.evaluator import evaluate
from src.tasks.ball_refiner_3d.evaluation.physics import PhysicsProtocol, physics_report
from src.tasks.ball_refiner_3d.generate_dataset.blcs_adapter import simulate_rally
from src.tasks.ball_refiner_3d.generate_dataset.generator import generate_dataset
from src.tasks.ball_refiner_3d.inference.files import predict_file
from src.tasks.ball_refiner_3d.model_io.checkpoint import load_checkpoint
from src.tasks.ball_refiner_3d.training.runner import run_training
from src.tasks.blcs.generate_dataset.simulation.net_contact import NetContact
from src.utils.paths import PROJECT_ROOT
from src.utils.physics.ball.record import EVENT_KINDS
from src.utils.schema.court import net_height_at_x

CONFIGS = str(PROJECT_ROOT / "src/tasks/ball_refiner_3d/configs")


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    root = tmp_path_factory.mktemp("shared-coordinate-data")
    with initialize_config_dir(version_base=None, config_dir=CONFIGS):
        cfg = compose(
            config_name="generate_dataset",
            overrides=[
                f"paths.data_root={root}",
                "generation.train_rallies=2",
                "generation.val_rallies=1",
                "generation.test_rallies=1",
                "generation.workers=1",
                # Keep multi-flight validation/test rallies after truncation, which
                # the toss of an opening serve would fill on its own.
                "generation.seed=992",
                "rally.serve_probability=0.0",
                "generation.min_frames=32",
                "rally.max_total_frames=256",
            ],
        )
    path = generate_dataset(cfg)
    with pytest.raises(FileExistsError):
        generate_dataset(cfg)
    return root, path


def test_net_preset_saves_both_physical_outcomes_and_reproduces_coordinates(tmp_path):
    torch.set_num_threads(1)
    with initialize_config_dir(version_base=None, config_dir=CONFIGS):
        cfg = compose(
            config_name="generate_dataset",
            overrides=[
                f"paths.data_root={tmp_path}",
                "generation=net_contacts",
                "generation.train_rallies=2",
                "generation.val_rallies=1",
                "generation.test_rallies=1",
                "generation.workers=1",
                "generation.net_contact_fraction=1",
            ],
        )
    dataset = SharedDataset(generate_dataset(cfg))
    manifest = dataset.manifest
    assert manifest["event_counts"]["net"] == 4
    assert manifest["net_contact_counts"] == {"crossed": 3, "dropped": 1}
    assert manifest["events_by_split"]["train"]["net_contact_counts"] == {
        "crossed": 1,
        "dropped": 1,
    }
    for rally, row in zip(dataset.rallies, manifest["records"], strict=True):
        record = rally.physics
        shots = np.flatnonzero(record.event_kind == EVENT_KINDS.index("shot"))
        (net,) = np.flatnonzero(record.event_kind == EVENT_KINDS.index("net"))
        shot = shots[shots < net][-1]
        bounces = np.flatnonzero(record.event_kind == EVENT_KINDS.index("bounce"))
        bounce = bounces[bounces > net][0]
        side = np.sign(record.event_position[shot, 1])
        opens_with_serve = record.event_kind[0] == EVENT_KINDS.index("toss")
        assert (row["serve_draws"] is not None) == opens_with_serve
        x, y, z = record.event_position[net]
        assert abs(y) <= 0.030001
        assert rally.events[record.event_frames()[net]] & 4
        assert record.integrate_segments(rally.xyz).tobytes() == rally.xyz.tobytes()
        if row["net_contact"] == "crossed":
            assert net_height_at_x(float(x)) - 0.03 < z <= net_height_at_x(float(x))
            assert side * record.event_position[bounce, 1] < 0
            assert np.any(shots > bounce)
        else:
            assert row["net_contact"] == "dropped" and row["end_reason"] == "net_fault"
            assert side * record.event_position[bounce, 1] > 0
            assert not np.any(shots > net)


def test_net_preset_resamples_an_aimed_shot_outside_the_net_posts(tmp_path):
    with initialize_config_dir(version_base=None, config_dir=CONFIGS):
        cfg = compose(
            config_name="generate_dataset",
            overrides=["generation=net_contacts", f"paths.data_root={tmp_path}"],
        )
    _, _, generation, cameras, physics = generation_config(cfg)
    # This rally's first proposal crosses left of the post and lands outside
    # the receiving grid. The same assigned outcome must survive the retry.
    _, record, _, _, attempts = simulate_rally(
        43, generation, cameras, physics, NetContact.CROSSED
    )
    assert attempts > 1
    assert np.count_nonzero(record.event_mask() & 4) == 1


PHYSICS_OVERRIDES = [
    "model.physics_heads=true",
    "loss.physics.field_weight=1.0",
    "loss.physics.segment_weight=1.0",
    "loss.physics.reconstruction_weight=1.0",
    "loss.physics.consistency_weight=1.0",
]


@pytest.mark.parametrize(
    "dimensions,architecture,gan,gan_only,physics",
    [
        (3, "regression", False, False, False),
        (3, "regression", True, False, False),
        (3, "flow", False, False, False),
        (3, "regression", True, True, False),
        (3, "regression", False, False, True),
    ],
)
def test_shared_training_roundtrip(
    shared, tmp_path, monkeypatch, dimensions, architecture, gan, gan_only, physics
):
    torch.set_num_threads(1)
    # Exercise the real nonlinear fit and saved diagnostics with a smoke budget.
    # Numerical convergence of the production protocol has separate unit tests.
    protocol = PhysicsProtocol(
        fit_segment_iterations=0,
        fit_iterations=1,
        fit_starts=((0.007, 0.001, 0, 0),),
    )
    monkeypatch.setattr(
        "src.tasks.ball_refiner_3d.evaluation.evaluator.physics_report",
        partial(physics_report, protocol=protocol),
    )
    root, dataset_path = shared
    data = SharedDataset(dataset_path)
    assert all(32 <= len(rally.xyz) <= 64 for rally in data.rallies)
    assert all(
        len(rally.physics.segments) >= 2
        for split in ("val", "test")
        for rally in data.split(split)
    )
    assert len(list((dataset_path / "rallies").glob("*.npz"))) == 4
    split_ids = {
        name: {r.name for r in data.split(name)} for name in ("train", "val", "test")
    }
    assert not split_ids["train"] & (split_ids["val"] | split_ids["test"])
    assert not split_ids["val"] & split_ids["test"]
    schedule_overrides = (
        [
            "loss.reconstruction.enabled=true",
            "loss.reconstruction.final_weight=0",
            "loss.reconstruction.start_step=1",
            "loss.reconstruction.decay_steps=2",
        ]
        if gan_only
        else []
    )
    with initialize_config_dir(version_base=None, config_dir=CONFIGS):
        cfg = compose(
            config_name="train",
            overrides=[
                *schedule_overrides,
                *(PHYSICS_OVERRIDES if physics else []),
                f"paths.data_root={root}",
                f"paths.output_root={tmp_path}",
                "run.output_dir=ball_refiner/train/integration/cpu",
                "run.gpus=0",
                "training.steps=4",
                "training.batch_size=2",
                "training.evaluate_every=2",
                "training.log_every=1",
                "training.cpu_threads=1",
                "training.gan.transition.start_step=1",
                "training.gan.schedule_enabled=true",
                "training.gan.warmup_steps=2",
                "training.gan.discriminator.num_layers=1",
                f"training.gan.enabled={str(bool(gan)).lower()}",
                f"model.dimensions={dimensions}",
                f"model.architecture={architecture}",
                "model.ffn_dim=64",
                "model.rope_dim=8",
                "model.width=16",
                "model.layers=1",
                "model.heads=2",
                "data.window.length=32",
                "data.window.max_length=64",
                "model.flow_steps=3",
            ],
        )
    output = run_training(cfg)
    with pytest.raises(FileExistsError):
        run_training(cfg)
    rows = [
        json.loads(line)
        for line in (output / "learning_curve.jsonl").read_text().splitlines()
    ]
    target_weight = 1.0
    assert [row["gan_weight_current"] for row in rows] == (
        [0.0, target_weight / 2, target_weight, target_weight] if gan else [0.0] * 4
    )
    assert [row["reconstruction_weight_current"] for row in rows] == (
        [1.0, 0.5, 0.0, 0.0] if gan_only else [1.0] * 4
    )
    for row in rows:
        assert row["weighted_reconstruction"] == pytest.approx(
            row["reconstruction"] * row["reconstruction_weight_current"]
        )
        assert row["total"] == pytest.approx(
            row["weighted_reconstruction"]
            + row["weighted_gan"]
            + row["weighted_event"]
            + row["weighted_physics"],
            rel=1e-5,
        )
        assert (row["weighted_physics"] > 0) == physics
        if physics:
            assert row["weighted_physics"] == pytest.approx(
                sum(
                    row[f"physics_{name}"]
                    for name in ("field", "segment", "reconstruction", "consistency")
                ),
                rel=1e-5,
            )
    last = torch.load(
        output / "logs/version_0/checkpoints/last.ckpt", weights_only=True
    )
    assert last["step"] == 4
    assert {
        int(state["step"]) for state in last["optimizer_states"][0]["state"].values()
    } == {4}
    assert any((output / "logs/version_0").glob("events.out.tfevents.*"))
    if gan:
        assert {
            int(state["step"])
            for state in last["optimizer_states"][1]["state"].values()
        } == {3}
        assert last["gan_weight"] == target_weight
    assert last["reconstruction_weight"] == (0.0 if gan_only else 1.0)
    if gan_only:
        assert all(
            row["total"] == pytest.approx(row["weighted_gan"] + row["weighted_event"])
            for row in rows[2:]
        )
    checkpoint = output / "logs/version_0/checkpoints/best.ckpt"
    model, metadata = load_checkpoint(checkpoint, torch.device("cpu"))
    assert model.config.width == 16 and model.config.layers == 1
    assert model.config.architecture == architecture
    assert metadata["manifest_sha256"] == data.manifest_hash
    from src.tasks.ball_refiner_3d.visualization.dataset_review.checkpoints import (
        describe,
    )

    entry = describe(
        checkpoint, "trained", data.manifest_hash, data.fps, tmp_path / "review-cache"
    )
    assert entry.info["compatible"], entry.info["reason"]
    assert entry.info["method"] == (
        "flow" if architecture == "flow" else "gan" if gan else "regression"
    )
    assert (
        entry.info["evaluation_profile"]["augmentation_seed"]
        == cfg.data.evaluation_seed
    )
    config = replace(
        parse_section(CorruptionConfig, dict(cfg.augmentation)),
        event_probability=cfg.data.evaluation_event_probability,
    )
    test = prepare(
        data.split("test"),
        dimensions,
        config,
        cfg.data.evaluation_seed,
        event_sigma_frames=cfg.loss.event.sigma_frames,
    )
    _, repeated = evaluate(
        model,
        test,
        torch.device("cpu"),
        seed=cfg.data.evaluation_seed,
        batch_size=2,
        physics=False,
    )
    with np.load(output / "predictions/pred_test.npz") as saved:
        np.testing.assert_array_equal(saved["prediction"], repeated["prediction"])
        physics_arrays = (
            "integrated",
            "integrated_segment",
            "integrated_truth_segments",
            "physics_rally_id",
            "physics_field",
            "physics_surface_probability",
        )
        assert all((name in saved.files) == physics for name in physics_arrays)
        # Saved with physics=True, repeated without: the arrays do not depend on it.
        for name in physics_arrays if physics else ():
            np.testing.assert_array_equal(saved[name], repeated[name])
        if physics:
            frames = len(saved["prediction"])
            assert saved["integrated_truth_segments"].shape == (frames, dimensions)
            assert saved["integrated_segment"].shape == (frames,)
            assert saved["physics_field"].shape == (len(test), 4)
            np.testing.assert_array_equal(
                saved["physics_rally_id"], [r.source.index for r in test]
            )
        np.testing.assert_array_equal(
            saved["event_probability"], repeated["event_probability"]
        )
        assert saved["event_classes"].tolist() == ["shot", "bounce", "net"]
    final_model, _ = load_checkpoint(
        output / "logs/version_0/checkpoints/last.ckpt", torch.device("cpu")
    )
    _, repeated_last = evaluate(
        final_model,
        test,
        torch.device("cpu"),
        seed=cfg.data.evaluation_seed,
        batch_size=2,
        physics=False,
    )
    with (
        np.load(output / "predictions_last/pred_test.npz") as final,
        np.load(output / "predictions/pred_test.npz") as saved,
    ):
        np.testing.assert_array_equal(final["prediction"], repeated_last["prediction"])
        for key in (
            "target",
            "input",
            "missing",
            "event",
            "event_target",
            "rally_id",
            "view_id",
            "frame_id",
        ):
            np.testing.assert_array_equal(final[key], saved[key])
    first_report = json.loads(
        (output / "predictions/diagnostic_metrics.json").read_text()
    )
    final_report = json.loads(
        (output / "predictions_last/diagnostic_metrics.json").read_text()
    )
    for report in (first_report, final_report):
        assert report["physics"]["settings"]["fit_iterations"] == 1
        assert report["physics"]["settings"]["fit_segment_iterations"] == 0
        assert len(report["physics"]["settings"]["fit_starts"]) == 1
        assert np.isfinite(report["physics"]["fit_residual_rmse"]["all"])
    assert (
        first_report["evaluation_input_sha256"]
        == final_report["evaluation_input_sha256"]
    )
    assert (
        final_report["checkpoint_kind"] == "last"
        and final_report["checkpoint_step"] == 4
    )
    assert first_report["checkpoint_step"] == metadata["step"]
    for directory in ("predictions", "predictions_last"):
        metrics = json.loads((output / directory / "metrics.json").read_text())
        assert all(
            type(value) in (int, float) for value in metrics.values()
        )  # knowledge importer contract
        assert ("test_integrated_rmse_m" in metrics) == physics
        assert "test_fit_residual_rmse_m" in metrics
    rally = test[0]
    coordinates = rally.corrupted.xyz_m[None]
    missing = rally.corrupted.missing_3d[None]
    source = tmp_path / "input.npz"
    np.savez(source, coordinates=coordinates, missing=missing, fps=np.asarray(60))
    destination = tmp_path / "prediction.npz"
    predict_file(checkpoint, source, destination, device="cpu", seed=42, batch_size=2)
    with np.load(destination) as predicted:
        assert predicted["coordinates"].shape == coordinates.shape
        assert np.isfinite(predicted["coordinates"]).all()
        assert predicted["event_probability"].shape == (*missing.shape, 3)
        assert predicted["event_classes"].tolist() == ["shot", "bounce", "net"]
        assert (
            (predicted["event_probability"] >= 0)
            & (predicted["event_probability"] <= 1)
        ).all()
        np.testing.assert_array_equal(predicted["input_missing"], missing)
        assert ("integrated_coordinates" in predicted.files) == physics
        if physics:
            assert str(predicted["schema"]) == "ball_refiner_3d.physics_prediction.v2"
            assert predicted["integrated_coordinates"].shape == coordinates.shape
            assert np.isfinite(predicted["integrated_coordinates"]).all()
            segment = predicted["segment"][0]
            assert segment[0] == 0 and np.all(np.diff(segment) >= 0)
            count = segment.max() + 1
            assert predicted["segment_velocity_mps"].shape == (1, count, 3)
            assert predicted["surface_probability"].sum() == pytest.approx(1, abs=1e-5)
            assert (predicted["k_drag"] > 0).all() and (predicted["k_magnus"] > 0).all()
    with pytest.raises(FileExistsError):
        predict_file(
            checkpoint, source, destination, device="cpu", seed=42, batch_size=2
        )


def test_dry_run_records_that_nothing_was_validated(shared, tmp_path):
    root, _ = shared
    with initialize_config_dir(version_base=None, config_dir=CONFIGS):
        config = compose(
            config_name="train",
            overrides=[
                f"paths.data_root={root}",
                f"paths.output_root={tmp_path}",
                "run.output_dir=dry",
                "run.dry_run=true",
                "training.batch_size=2",
                "training.cpu_threads=1",
                "model.width=16",
                "model.layers=1",
                "model.heads=2",
                "model.rope_dim=8",
                "model.ffn_dim=64",
                "data.window.length=32",
                "data.window.max_length=64",
            ],
        )
    state = json.loads((run_training(config) / "state.json").read_text())
    assert state == {
        "status": "trained",
        "step": 1,
        "best_step": 0,
        "best_val_rmse": None,
    }


@pytest.mark.parametrize(
    "architecture,gan", [("regression", False), ("flow", False), ("regression", True)]
)
def test_native_resume_matches_uninterrupted_partial_final_epoch(
    shared, tmp_path, architecture, gan
):
    import pytorch_lightning as pl

    from src.tasks.ball_refiner_3d.training.runner import RefinerTrainingRunner

    class DeliberateStop(RuntimeError):
        pass

    class StopAfterBlock(pl.Callback):
        def on_train_epoch_start(self, trainer, module):
            if trainer.current_epoch == 1:
                raise DeliberateStop(
                    "simulate interruption after saved validation block"
                )

    root, _ = shared
    with initialize_config_dir(version_base=None, config_dir=CONFIGS):
        config = compose(
            config_name="train",
            overrides=[
                f"paths.data_root={root}",
                f"paths.output_root={tmp_path}",
                "run.output_dir=interrupted",
                "run.gpus=0",
                "run.test_after_fit=false",
                "training.steps=5",
                "training.evaluate_every=2",
                "training.log_every=3",
                "training.batch_size=2",
                "training.cpu_threads=1",
                f"model={architecture}",
                "model.width=16",
                "model.layers=1",
                "model.heads=2",
                "model.rope_dim=8",
                "model.ffn_dim=64",
                "data.window.length=32",
                "data.window.max_length=64",
                "model.flow_steps=3",
                "model.dropout=0.1",
                f"training.gan.enabled={str(gan).lower()}",
                "training.gan.schedule_enabled=true",
                "training.gan.transition.start_step=1",
                "training.gan.warmup_steps=2",
                "training.gan.discriminator.num_layers=1",
            ],
        )

    class InterruptibleRunner(RefinerTrainingRunner):
        def callbacks_extra(self, *_):
            return [StopAfterBlock()]

    runner = InterruptibleRunner()
    with pytest.raises(DeliberateStop):
        runner.run(config)
    output = tmp_path / "interrupted"
    checkpoint = output / "logs/version_0/checkpoints/last.ckpt"
    assert torch.load(checkpoint, weights_only=True)["step"] == 2
    config.paths.checkpoint_root = str(tmp_path)
    config.run.resume = "interrupted/logs/version_0/checkpoints/last.ckpt"
    run_training(config)
    resumed = torch.load(checkpoint, weights_only=True)
    config.run.resume = None
    config.run.output_dir = "uninterrupted"
    full = run_training(config)
    uninterrupted = torch.load(
        full / "logs/version_0/checkpoints/last.ckpt", weights_only=True
    )
    assert resumed["step"] == uninterrupted["step"] == 5
    assert resumed["epoch"] == uninterrupted["epoch"] == 2
    for key, expected in uninterrupted["state_dict"].items():
        torch.testing.assert_close(resumed["state_dict"][key], expected, rtol=0, atol=0)
    for key in ("flow_rng", "torch_rng"):
        torch.testing.assert_close(resumed[key], uninterrupted[key], rtol=0, atol=0)
    actual = [
        json.loads(row)
        for row in (output / "learning_curve.jsonl").read_text().splitlines()
    ]
    expected = [
        json.loads(row)
        for row in (full / "learning_curve.jsonl").read_text().splitlines()
    ]
    assert [r["step"] for r in actual] == [3, 5]
    assert [{k: v for k, v in r.items() if k != "seconds"} for r in actual] == [
        {k: v for k, v in r.items() if k != "seconds"} for r in expected
    ]

"""Recording a generation must not change it, and must follow the recorded evaluation."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.ball.store import MANIFEST_SHA as BALL_SHA
from src.tasks.mono_scene_fm.configuration.experiments import experiments
from src.tasks.mono_scene_fm.features.store import (
    bind_version,
    finish,
    metadata,
    save_example,
)
from src.tasks.mono_scene_fm.inference.euler import generate
from src.tasks.mono_scene_fm.inference.trace import stack, trace_generation
from src.tasks.mono_scene_fm.models.process import Process
from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.models.transformer import Velocity
from src.tasks.mono_scene_fm.scripts import trace_example
from src.tasks.mono_scene_fm.skeleton.store import MANIFEST_SHA, Skeleton
from src.tasks.mono_scene_fm.training.data import Dataset, statistics
from src.tasks.mono_scene_fm.training.features import Stream
from src.tasks.mono_scene_fm.training.runner import LAST
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.io import save_json
from tests.integration.tasks.mono_scene_fm.test_fm_lifecycle import (  # noqa: F401
    CPU,
    _vjepa_example,
    feedback_body,
    files,
)


@pytest.fixture(autouse=True)
def body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    feedback_body(tmp_path, monkeypatch)


def same(a: Scene, b: Scene) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def test_recording_is_bitwise_neutral_and_keeps_every_step(monkeypatch) -> None:
    cfg, src = _vjepa_example("e029-vjepa-comb")
    cfg = cfg.model_copy(update={"steps": 16})
    stats = statistics([src])
    torch.manual_seed(42)
    model = Velocity(cfg).eval()
    inputs = dict(pose=src.pose, ball_2d=src.ball_2d)
    plain = generate(model, stats, src.features, src.frames, 3, **inputs)

    fed = []
    feedback = Velocity.feedback

    def spy(self, cond, estimate, **options):
        if estimate is not None:
            fed.append(estimate)
        return feedback(self, cond, estimate, **options)

    monkeypatch.setattr(Velocity, "feedback", spy)
    trace = trace_generation(model, stats, src.features, src.frames, 3, **inputs)
    assert same(trace.states[-1], plain)
    assert not model._forward_hooks
    assert same(generate(model, stats, src.features, src.frames, 3, **inputs), plain)

    assert trace.times.tolist() == [k / 16 for k in range(16)]
    assert len(trace.states) == 17 and len(trace.estimates) == 16
    noise = Process(cfg).initial(src.frames, torch.Generator().manual_seed(3))
    assert same(trace.states[0], stats.decode(noise))
    # The sampler feeds back all but the last estimate. Those are the saved ones.
    assert all(same(a, b) for a, b in zip(trace.estimates[:-1], fed[:15], strict=True))
    # Euler moves 1 / (steps left) of the way to the clean estimate. With one step
    # left it lands on it. Decoding is affine, so this also holds in metres.
    for k, estimate in enumerate(trace.estimates):
        for x, clean, after in zip(
            trace.states[k], estimate, trace.states[k + 1], strict=True
        ):
            expected = x + (clean - x) / (16 - k)
            torch.testing.assert_close(after, expected, rtol=1e-5, atol=1e-4)
    arrays = stack(trace.estimates)
    assert arrays["body_6d"].shape == (16, src.frames, 4, 21, 6)
    assert np.array_equal(arrays["scale"][7], trace.estimates[7].static[:, 10])
    assert trace.pose is not None and trace.ball_2d is not None
    assert torch.equal(trace.pose.joints, src.pose.joints)
    assert torch.equal(trace.ball_2d, src.ball_2d)

    cfg, src = _vjepa_example("e023-vjepa-reread")
    with pytest.raises(ValueError, match="twice"):
        trace_generation(Velocity(cfg).eval(), stats, src.features, src.frames)


NAME, TRAIN, EVALUATION = (
    "e029-vjepa-comb",
    "20261224T000000Z-0001",
    "20261225T000000Z-0002",
)
ARGS = ["generate", NAME, TRAIN, EVALUATION, "clip_035-cam0"]


@pytest.fixture
def evaluation(files, tmp_path, monkeypatch) -> Path:  # noqa: F811
    """A checkpoint, features and one evaluation, laid out as on meiji-ia."""
    source, _, _ = files
    source.rows[0]["split"] = "val"
    for row in source.rows:
        table = dict(source.read(row))
        k: np.ndarray = np.arange(row["frames"], dtype=np.int32)
        path = source.inputs / row["file"]
        np.savez(path, **table, k=k, seconds=k / 30)
        row["sha256"] = file_sha256(path)
    base = experiments()[NAME]
    (spec,) = base.features
    spec = spec.model_copy(update=dict(dim=8, grid=(2, 4)))
    size = dict(width=16, heads=2, layers=1, steps=2)
    small = base.model_copy(update=dict(size, features=(spec,)))
    identity = dict(
        version=spec.version,
        model=spec.backbone,
        revision="test",
        model_files_sha256="a" * 64,
        frozen=dict(trainable=0, training_modules=0),
        kind="video",
        grid=[2, 4],
        dim=8,
        frame_stride=2,
    )
    root = tmp_path / spec.version
    bind_version(root, identity)
    records = []
    for row in source.rows:
        meta = metadata(row, source.read(row), identity)
        save_example(root, torch.randn(meta["shape"]).bfloat16(), meta)
        key = f"{row['clip']}-{row['camera']}"
        records.append(
            dict(
                clip=row["clip"],
                camera=row["camera"],
                split=row["split"],
                file=f"{key}/features.safetensors",
                sha256=file_sha256(root / key / "features.safetensors"),
                meta=f"{key}/meta.json",
                meta_sha256=file_sha256(root / key / "meta.json"),
                shape=meta["shape"],
            )
        )
    finish(root, identity, records, count=2)

    def pose(row, table):
        joints = torch.zeros(row["frames"], 4, 17, 4)
        joints[:, :, 5:] = torch.tensor([380.0, 200.0, 0.9, 1.0])
        camera = np.column_stack([table[k] for k in ("K", "R", "t")])
        return Skeleton(joints, torch.from_numpy(camera).float())

    def ball(row, table):
        points = torch.zeros(row["frames"], 4)
        points[::2] = torch.tensor([350.0, 210.0, 0.8, 1.0])
        return points

    class Store:
        def __init__(self, read):
            self.read = read

    monkeypatch.setattr(trace_example, "gpu_device", lambda: CPU)
    monkeypatch.setattr(trace_example, "VideoInputs", lambda _: source)
    monkeypatch.setattr(trace_example, "feature_directory", lambda _: root)
    monkeypatch.setattr(trace_example, "experiments", lambda: {NAME: small})
    monkeypatch.setattr(trace_example, "SkeletonStore", lambda _: Store(pose))
    monkeypatch.setattr(trace_example, "BallStore", lambda _, *, version: Store(ball))

    stream = Stream(source, root, spec, smoke=False)
    grids = [stream.verify(row, source.read(row)).open() for row in source.rows]
    dataset = dict(
        inputs_sha256=source.manifest_sha,
        skeleton_sha256=MANIFEST_SHA,
        ball_sha256=BALL_SHA,
        **stream.provenance(),
    )
    cfg = Dataset([], [], dataset, (stream.spec,)).bind(small)
    _, src = _vjepa_example(NAME)
    stats = statistics([src])
    # Live and averaged weights differ, so loading the wrong ones is visible.
    torch.manual_seed(1)
    live, ema = Velocity(cfg), Velocity(cfg).eval()
    runs = tmp_path / "root/runs"
    checkpoint = runs / TRAIN / "result-files" / NAME / LAST
    checkpoint.parent.mkdir(parents=True)
    torch.save(
        dict(
            config=cfg.model_dump(),
            dataset=dataset,
            commit="train",
            seed=cfg.seed,
            torch=str(torch.__version__),
            device="cpu",
            generation_weights="ema",
            step=cfg.updates,
            model=live.state_dict(),
            ema=ema.state_dict(),
            mean=tuple(stats.mean),
            std=tuple(stats.std),
            temporal_rms=None,
        ),
        checkpoint,
    )
    recorded: Path = runs / EVALUATION / "result-files" / NAME
    (recorded / "predictions").mkdir(parents=True)
    save_json(
        dict(
            stage="evaluate",
            experiment=NAME,
            source_run=TRAIN,
            commit="evaluate",
            config=cfg.model_dump(),
            dataset=dataset,
            source_sha256=file_sha256(checkpoint),
            generation_weights="ema",
        ),
        recorded / "summary.json",
    )
    row = source.rows[0]
    table = source.read(row)
    scene = generate(
        ema,
        stats,
        grids[0],
        row["frames"],
        pose=pose(row, table),
        ball_2d=ball(row, table),
    )
    np.savez(recorded / "predictions/clip_035-cam0.npz", **scene.arrays())
    output = tmp_path / "out"
    output.mkdir()
    monkeypatch.setenv("USER", "tester")
    monkeypatch.setenv("LSB_JOBID", "1")
    monkeypatch.setenv("TENNIS_MEIJI_IA_ROOT", str(tmp_path / "root"))
    monkeypatch.setenv("TENNIS_MEIJI_IA_OUTPUT_DIR", str(output))
    return recorded


def test_entry_reproduces_the_saved_prediction_and_reports_a_mismatch(
    evaluation, tmp_path
) -> None:
    output = tmp_path / "out"
    prediction = evaluation / "predictions/clip_035-cam0.npz"
    trace_example.main(ARGS)
    report = json.loads((output / "summary.json").read_text())
    for check in ("final_state_vs_saved_prediction", "final_estimate_vs_final_state"):
        assert set(report[check]) == set(np.load(prediction).files)
    assert all(
        v == dict(max_abs=0.0, identical=True)
        for v in report["final_state_vs_saved_prediction"].values()
    )
    states, estimates = (np.load(output / f"{n}.npz") for n in ("states", "estimates"))
    assert states["s"].tolist() == [0, 0.5, 1] and estimates["s"].tolist() == [0, 0.5]
    assert states["player_position"].shape == (3, 4, 4, 3)
    assert estimates["smpl_betas"].shape == (2, 4, 10)
    seen = np.load(output / "inputs_2d.npz")
    assert seen["ball_valid"].tolist() == [True, False, True, False]
    np.testing.assert_allclose(
        seen["ball_source_px"][0], [875.75, 506.95536], atol=1e-3
    )
    assert seen["frame"].tolist() == [0, 2, 4, 6]
    assert not seen["joints_valid"][:, :, :5].any()
    assert report["sha256"]["states.npz"] == file_sha256(output / "states.npz")

    arrays = dict(np.load(prediction))
    np.savez(prediction, **dict(arrays, scale=arrays["scale"] + 0.5))
    trace_example.main(ARGS)
    changed = json.loads((output / "summary.json").read_text())
    checks = changed["final_state_vs_saved_prediction"]
    assert checks["scale"]["max_abs"] == pytest.approx(0.5, abs=1e-6)
    assert {k for k, v in checks.items() if not v["identical"]} == {"scale"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(source_run="20261224T000000Z-0009"), "another experiment"),
        (dict(source_sha256="0" * 64), "mismatch"),
        (dict(generation_weights="model"), "other weights"),
    ],
)
def test_entry_rejects_another_evaluation(evaluation, change, message) -> None:
    path = evaluation / "summary.json"
    save_json(json.loads(path.read_text()) | change, path)
    with pytest.raises(ValueError, match=message):
        trace_example.main(ARGS)


def test_entry_rejects_other_inputs_and_training_examples(evaluation) -> None:
    path = evaluation / "summary.json"
    record = json.loads(path.read_text())
    record["dataset"]["feature_metadata_sha256"]["clip_035-cam0"] = "0" * 64
    save_json(record, path)
    with pytest.raises(ValueError, match="Inputs differ"):
        trace_example.main(ARGS)
    with pytest.raises(ValueError, match="validation"):
        trace_example.main([*ARGS[:-1], "clip_057-cam0"])

"""Small CPU contracts using actual BF16 files, optimization, FK and MP4 I/O."""

from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pytest
import torch

from src.submodules.configuration import SmplAssetPaths
from src.submodules.smpl_assets import SMPL_ASSET_SOURCES
from src.submodules.vendor.gvhmr.body_model import SmplxLite
from src.tasks.mono_scene_fm.configuration.flow import FlowConfig
from src.tasks.mono_scene_fm.evaluation.body import Body
from src.tasks.mono_scene_fm.evaluation.report import evaluate
from src.tasks.mono_scene_fm.features.inputs import (
    INPUT_SHA,
    MODEL,
    REVISION,
    VideoInputs,
)
from src.tasks.mono_scene_fm.features.runtime import MODEL_SHA
from src.tasks.mono_scene_fm.features.store import (
    bind_version,
    check_example,
    finish,
    metadata,
    save_example,
)
from src.tasks.mono_scene_fm.inference.euler import generate
from src.tasks.mono_scene_fm.models.state import Scene
from src.tasks.mono_scene_fm.models.transformer import Velocity
from src.tasks.mono_scene_fm.training.data import (
    Dataset,
    Example,
    load_dataset,
    statistics,
)
from src.tasks.mono_scene_fm.training.runner import (
    LAST,
    RECOVERY,
    monitor,
    reproduce,
    restore,
    train,
)
from src.tasks.mono_scene_fm.training.timing import time_updates, timing_config
from src.tasks.mono_scene_fm.visualization.replay import replay
from src.tennis_scene.analytics.ingest.input_files import file_sha256
from src.utils.artifact_store import LocalArtifactStore
from src.utils.io import save_json

CPU = torch.device("cpu")


def example(clip: str, n: int, split: str) -> Example:
    row = dict(clip=clip, camera="cam0", frames=n, file=f"{clip}-cam0.npz", split=split)
    frame: np.ndarray = np.arange(n, dtype=np.int32) * 2
    table = dict(
        frame=frame,
        pts=frame * 1001,
        patch_center_s=[(k + min(k + 1, n - 1)) / 60 for k in range(0, n, 2)],
        K=np.array([[400.0, 0, 384], [0, 400, 224], [0, 0, 1]]),
        R=np.eye(3),
        t=np.array([0.0, 0.0, 20.0]),
    )
    table["patch_center_s"] = np.array(table["patch_center_s"])
    ball = torch.zeros(n, 3)
    ball[:, 0] = torch.arange(n)
    ball[-1, 0] = 100
    players = torch.zeros(n, 4, 135)
    players[..., 0] = torch.tensor([-2.0, 2.0, -3.0, 3.0])
    players[..., 1] = torch.tensor([-5.0, -6.0, 5.0, 4.0])
    players[..., 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).repeat(22)
    players[-1, 0, 0] = 90
    static = torch.zeros(4, 11)
    static[:, 0] = n
    static[:, 10] = 1.0
    teacher = Scene(ball, players, static).arrays()
    valid: np.ndarray = np.ones((n, 4), bool)
    valid[-1, 0] = False
    teacher.update(
        frame=frame,
        ball_weight=(np.arange(n) < n - 1).astype(np.float32),
        player_smpl_valid=valid,
        player_weight=valid.astype(np.float32),
        player_pelvis_weight=valid.astype(np.float32),
        player_position_smoothed=np.zeros_like(valid),
        body_camera=np.arange(4, dtype=np.int8),
        body_camera_matches=np.arange(4) == 0,
        player_kp_3d=np.zeros((n, 4, 17, 3), np.float32),
        player_kp_3d_vis=np.ones((n, 4, 17), bool),
    )
    return Example(
        row, table, teacher, torch.randn((n + 1) // 2, 14, 24, 2048).bfloat16()
    )


@pytest.fixture
def files(tmp_path: Path) -> tuple[VideoInputs, Path, Path]:
    # Only the immutable match_001 index is replaced by two synthetic input rows.
    source = VideoInputs.__new__(VideoInputs)
    source.inputs = tmp_path / "inputs"
    source.inputs.mkdir()
    source.rows = []
    cache = tmp_path / "v1"
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    records = []
    identity = dict(
        version="v1",
        revision=REVISION,
        model=MODEL,
        model_files_sha256=MODEL_SHA,
        frozen=dict(trainable=0, training_modules=0),
    )
    bind_version(cache, identity)
    for name, n in (("clip_035", 4), ("clip_057", 3)):
        e = example(name, n, "train")
        key = e.row["file"]
        np.savez(source.inputs / key, **e.table)
        np.savez(teacher / key, **e.teacher)
        row = dict(**e.row, sha256=file_sha256(source.inputs / key))
        source.rows.append(row)
        records.append(
            dict(
                **e.row,
                sha256=file_sha256(teacher / key),
                valid_players=int(e.teacher["player_weight"].sum()),
                ball_frames=n - 1,
            )
        )
        save_example(
            cache,
            e.features,
            dict(
                **metadata(row, e.table, identity),
                video_grid_thw=[[2, 28, 48]],
                video_tokens=672,
                tokens=700,
                input_ids_sha256="f" * 64,
                seconds=2.0,
                peak_allocated=0,
                peak_reserved=0,
            ),
        )
    save_json(
        dict(
            schema_version=1,
            version="draft",
            inputs_sha256=INPUT_SHA,
            status="draft",
            release_version="s5-test-only",
            test_only=True,
            examples=records,
        ),
        teacher / "manifest.json",
    )
    return source, cache, teacher


def mini_body(tmp_path: Path) -> Body:
    # Real GVHMR forward with a small artificial skin. Joint 1 has a known beta derivative.
    path = tmp_path / "model.npz"
    template: np.ndarray = np.zeros((55, 3), np.float32)
    template[:, 0] = np.arange(55) % 5
    template[:, 1] = np.arange(55) // 5
    shapes: np.ndarray = np.zeros((55, 3, 10), np.float32)
    shapes[1, 0, 0] = 0.25
    np.savez(
        path,
        v_template=template,
        shapedirs=shapes,
        posedirs=np.zeros((55, 3, 486), np.float32),
        J_regressor=np.eye(55),
        weights=np.eye(55),
        f=np.array([[0, 1, 2]]),
        kintree_table=np.stack((np.zeros(55), np.arange(55))),
        hands_meanl=np.zeros(45),
        hands_meanr=np.zeros(45),
    )
    model = SmplxLite(
        model_path=path,
        smpl_assets=SmplAssetPaths(**dict.fromkeys(SMPL_ASSET_SOURCES, path)),
    )
    return Body(model, torch.eye(55)[:18], CPU)


def test_verified_rows_and_train_moments_do_not_use_fills(files) -> None:
    data = load_dataset(*files, smoke=True)
    moments = statistics(data.train)
    assert moments.mean.ball[0] == pytest.approx(0.8)
    assert moments.mean.players[0, 0] == -2
    assert moments.mean.static[1, 0] == 3.5
    sample = data.train[0]
    state = moments.normalize(sample.target())
    assert state.ball[-1, 0] > 50 and state.players[-1, 0, 0] > 1e5
    assert sample.weights().ball[-1] == 0 and sample.weights().players[-1, 0] == 0
    with pytest.raises(ValueError, match="train"):
        statistics([example("other", 2, "val")])
    with pytest.raises(ValueError, match="unreviewed"):
        load_dataset(*files, smoke=False)
    src, cache, teacher = files
    path = teacher / src.rows[0]["file"]
    manifest = teacher / "manifest.json"
    row = json.loads(manifest.read_text())
    np.savez(path, **{**sample.teacher, "frame": sample.teacher["frame"] + 1})
    row["examples"][0]["sha256"] = file_sha256(path)
    save_json(row, manifest)
    with pytest.raises(ValueError, match="timing"):
        load_dataset(*files, smoke=True)


def config(purpose: str, *, ema_decay: float | None, schedule: str) -> FlowConfig:
    return FlowConfig(
        purpose=purpose,
        width=16,
        heads=2,
        layers=1,
        rope_max_rad_per_s=30.0,
        rope_base=10000.0,
        steps=2,
        tau="logit_normal",
        projection="linear",
        projection_rank=None,
        updates=6,
        learning_rate=0.001,
        warmup_updates=2,
        schedule=schedule,
        ema_decay=ema_decay,
        checkpoint_every=3,
        validate_every=3,
    )


def test_s3time_updates_the_draft_pair_without_saving_weights(
    files, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _, _ = files
    data = load_dataset(*files, smoke=True)
    # The S2 files cover only two rows. Other examples contribute lengths only.
    source.rows.extend(dict(split="train", frames=3) for _ in range(174))
    source.rows.extend(dict(split="val", frames=900) for _ in range(44))
    values = config("production", ema_decay=0.999, schedule="cosine").model_dump()
    values.update(updates=1, warmup_updates=1000, learning_rate=2e-4)
    cfg = timing_config(json.dumps(values).encode())
    monkeypatch.setattr(
        torch, "save", lambda *a, **kw: pytest.fail("unexpected checkpoint")
    )
    result = time_updates(cfg, data, source, CPU)
    assert (result["updates"], result["excluded_updates"]) == (40, 4)
    assert list(result["examples"]) == ["clip_057-cam0", "clip_035-cam0"]
    assert result["train_frames"] == 529
    assert result["first_learning_rate"] == pytest.approx(2e-7)
    assert result["last_learning_rate"] == pytest.approx(8e-6)


@pytest.mark.parametrize("purpose", ["production", "smoke"])
def test_stdout_selection_preserves_all_metrics(
    files, tmp_path: Path, capsys: pytest.CaptureFixture[str], purpose: str
) -> None:
    data = load_dataset(*files, smoke=True)
    if purpose == "production":
        data = Dataset(data.train, [example("clip_val", 3, "val")], dict(smoke=False))
    cfg = config(purpose, ema_decay=None, schedule="constant").model_copy(
        update={"updates": 19, "validate_every": 4, "checkpoint_every": 6}
    )
    run = LocalArtifactStore(tmp_path / "run")
    train(cfg, data, run, "abc", CPU)
    stdout = capsys.readouterr().out.splitlines()
    metrics = (run.local_root / "logs/version_0/metrics.jsonl").read_text().splitlines()
    assert [json.loads(line)["step"] for line in metrics] == list(range(1, 20))
    if purpose == "smoke":
        assert stdout == metrics
    else:
        # After step 10: both, validation only, checkpoint only, off-cycle final.
        expected = [*range(1, 11), 12, 16, 18, 19]
        assert stdout == [metrics[step - 1] for step in expected]


def test_resume_replays_optimizer_schedule_ema_rng_and_next_example(
    files, tmp_path: Path
) -> None:
    d = load_dataset(*files, smoke=True)
    val = example("clip_val", 3, "val")
    data = Dataset(d.train, [val], dict(smoke=False))
    run = LocalArtifactStore(tmp_path / "full")
    cfg = config("production", ema_decay=0.9, schedule="cosine")
    full = train(cfg, data, run, "abc", CPU)
    interrupted = run.local_root / RECOVERY[1]
    with pytest.raises(ValueError, match="step"):
        restore(interrupted, cfg, data, "abc", CPU)
    resumed = LocalArtifactStore(tmp_path / "resumed")
    after = train(cfg, data, resumed, "abc", CPU, interrupted)
    assert full["final"]["val"] == after["final"]["val"]
    assert full["final"]["train"] == after["final"]["train"]

    def updates(store: LocalArtifactStore):
        path = store.local_root / "logs/version_0/metrics.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    logs = updates(run)
    assert [row["learning_rate"] for row in logs] == pytest.approx(
        [0.0005, 0.001, 0.00085355339, 0.0005, 0.00014644661, 0.0]
    )
    for original, recovered in zip(logs[3:], updates(resumed), strict=True):
        for key in ("name", "step", "learning_rate", "train"):
            assert original[key] == recovered[key]
    a, b = (
        torch.load(store.local_root / LAST, weights_only=True)
        for store in (run, resumed)
    )
    for key in ("model", "ema", "optimizer", "scheduler", "rng", "mean", "std"):
        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
    assert a["scheduler"]["last_epoch"] == 6
    assert a["scheduler"]["_last_lr"] == [0.0]
    _, _, previous = restore(run.local_root / LAST, cfg, data, "different", CPU)
    assert previous["commit"] == "abc"
    with pytest.raises(ValueError, match="provenance"):
        restore(interrupted, cfg, data, "different", CPU, final=False)
    damaged = torch.load(interrupted, weights_only=True)
    damaged["scheduler"]["last_epoch"] -= 1
    torch.save(damaged, tmp_path / "inconsistent.ckpt")
    with pytest.raises(ValueError, match="Scheduler"):
        train(
            cfg,
            data,
            LocalArtifactStore(tmp_path / "bad"),
            "abc",
            CPU,
            tmp_path / "inconsistent.ckpt",
        )


def test_ema_starts_at_initial_parameters_and_uses_post_update_weights(
    files, tmp_path: Path
) -> None:
    d = load_dataset(*files, smoke=True)
    data = Dataset(d.train, [example("clip_val", 3, "val")], dict(smoke=False))
    cfg = config("production", ema_decay=0.9, schedule="constant").model_copy(
        update={"updates": 2, "checkpoint_every": 1}
    )
    torch.manual_seed(42)
    initial = Velocity(cfg).state_dict()
    store = LocalArtifactStore(tmp_path / "two")
    train(cfg, data, store, "abc", CPU)
    first = torch.load(store.local_root / RECOVERY[1], weights_only=True)
    last = torch.load(store.local_root / LAST, weights_only=True)
    for name, value in initial.items():
        expected = (
            0.81 * value + 0.09 * first["model"][name] + 0.1 * last["model"][name]
        )
        torch.testing.assert_close(last["ema"][name], expected, atol=2e-7, rtol=1e-6)
    del last["ema"]
    torch.save(last, tmp_path / "missing.ckpt")
    with pytest.raises(ValueError, match="provenance"):
        restore(tmp_path / "missing.ckpt", cfg, data, "abc", CPU)


@pytest.mark.parametrize(("decay", "source"), [(None, "model"), (0.9, "ema")])
def test_train_reload_generate_evaluate_and_rank(
    files, tmp_path: Path, decay: float | None, source: str
) -> None:
    data = load_dataset(*files, smoke=True)
    cfg = config("smoke", ema_decay=decay, schedule="constant")
    store = LocalArtifactStore(tmp_path / "run")
    result = train(cfg, data, store, "abc", CPU)
    assert result["final"]["probe"]["total"] < result["initial_probe"]["total"]
    model, stats, saved = restore(store.local_root / LAST, cfg, data, "abc", CPU)
    assert model.weight_source == saved["generation_weights"] == source
    assert ("ema" in saved) == (decay is not None)
    torch.testing.assert_close(model.state_dict(), saved[source], atol=0, rtol=0)
    live = Velocity(cfg)
    live.load_state_dict(saved["model"])
    assert monitor(live, stats, data.train, CPU) == result["final"]["probe"]
    if decay is not None:
        assert monitor(model, stats, data.train, CPU) != result["final"]["probe"]
    diffs = reproduce(model, stats, data.train, saved)
    assert all(max(v.values()) == 0 for v in diffs.values())
    sample = example("clip_val", 3, "val")
    prediction = generate(model, stats, sample.features, sample.frames)
    assert not torch.equal(
        prediction.ball, generate(model, stats, sample.features, sample.frames, 1).ball
    )
    output = tmp_path / "eval"
    report = evaluate(model, stats, [sample], mini_body(tmp_path), output)
    assert report["generation_weights"] == source
    for name in ("seed0", "diversity", "best_of_8"):
        assert (
            json.loads((output / f"{name}.json").read_text())["generation_weights"]
            == source
        )
    assert report["constant"]["ball_m"] == pytest.approx(0.5)
    with np.load(output / "predictions/clip_val-cam0.npz", allow_pickle=False) as z:
        for k, v in prediction.arrays().items():
            np.testing.assert_array_equal(z[k], v)
    diversity = json.loads((output / "diversity.json").read_text())
    scores = [m["ball_m"] for m in diversity["seed_scores"]]
    assert len(scores) == 8 and report["seed0"]["ball_m"] == scores[0]
    assert diversity["per_example_std"]["mean"]["ball_m"] == pytest.approx(
        np.std(scores)
    )
    oracle = json.loads((output / "best_of_8.json").read_text())
    assert oracle["per_metric_minimum"]["mean"]["ball_m"] == min(scores)
    assert (
        json.loads((output / "ranking.json").read_text())["ball_m"][0]["name"]
        == sample.name
    )


def test_fk_keeps_root_orientation_shape_scale_and_writes_both_mp4s(
    tmp_path: Path,
) -> None:
    body = mini_body(tmp_path)
    e = example("clip_val", 3, "val")
    target = body(e.target())
    scene = e.target()
    scene.players[..., 3:9] = torch.tensor([0.0, -1.0, 0.0, 1.0, 0.0, 0.0])
    scene.static[:, 10] = 2.0
    predicted = body(scene)
    np.testing.assert_allclose(predicted.relative[0, 0, 1], [0, 3.5, 0])
    np.testing.assert_allclose(predicted.coco[0, 0, 0], [-2, -1.5, 0])
    assert np.all(predicted.relative[..., 0, :] == 0)
    replay(e, np.zeros((3, 448, 768, 3), np.uint8), target, predicted, tmp_path)
    for path, width in (("input.mp4", 768), ("court.mp4", 1152)):
        with av.open(str(tmp_path / path)) as video:
            stream = video.streams.video[0]
            assert stream.average_rate == 30 and stream.width == width
            frames = [f.to_ndarray(format="rgb24") for f in video.decode(stream)]
            assert len(frames) == 3 and not np.array_equal(frames[0], frames[1])


def test_fetch_uses_meiji_drive_prefix_and_rejects_bad_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.mono_scene_fm.scripts import flow

    run = "20261221T030000Z-abcd"
    prefix = "tennis_lab/outputs/mono_scene_fm"
    monkeypatch.setenv(
        "TENNIS_MEIJI_IA_DRIVE_OUTPUT_ROOT", f"{prefix}/evaluate/fm-s4/other-run"
    )
    archive = tmp_path / "remote"
    archived = archive / LAST
    archived.parent.mkdir(parents=True)
    archived.write_bytes(b"serialized model")
    save_json(
        dict(step=32, file=LAST.name, sha256=file_sha256(archived)),
        archive / "checkpoint.json",
    )

    class SimulatedStore(LocalArtifactStore):
        def fetch_file(self, path: Path) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((archive / self.relative_path(path)).read_bytes())

    def fake_store(directory: Path, remote_root: str) -> SimulatedStore:
        assert remote_root == f"{prefix}/train/fm-s3/{run}"
        return SimulatedStore(directory)

    monkeypatch.setattr(flow, "store", fake_store)
    assert flow.fetch(tmp_path / "local", run, True).read_bytes() == b"serialized model"
    archived.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA-256"):
        flow.fetch(tmp_path / "different_run", run, True)


@pytest.mark.parametrize(
    "name", ["e003c", "e003d", "e003e", "e007n-fm", "e007o-diffusion"]
)
def test_three_methods_fit_and_resume_with_dropout(
    files, tmp_path: Path, name: str
) -> None:
    from src.tasks.mono_scene_fm.configuration.experiments import experiments

    data = load_dataset(*files, smoke=True)
    cfg = experiments()[name].model_copy(
        update=dict(
            purpose="smoke",
            width=16,
            heads=2,
            layers=1,
            updates=32,
            warmup_updates=2,
            learning_rate=0.003,
            checkpoint_every=28,
            validate_every=28,
            seed=43,
        )
    )
    run = LocalArtifactStore(tmp_path / "full")
    result = train(cfg, data, run, "trial", CPU)
    assert result["final"]["probe"]["total"] < result["initial_probe"]["total"]
    assert "excluded_pelvis_fraction" in result["final"]["train"]
    resumed = LocalArtifactStore(tmp_path / "resume")
    after = train(cfg, data, resumed, "trial", CPU, run.local_root / RECOVERY[1])
    assert after["final"]["train"] == result["final"]["train"]
    model, stats, saved = restore(resumed.local_root / LAST, cfg, data, "trial", CPU)
    assert saved["seed"] == 43
    assert saved["scheduler"]["last_epoch"] == 32
    reproduce(model, stats, data.train, saved)
    assert saved["config"]["noise_sigma_frames"] == cfg.noise_sigma_frames
    if cfg.noise_sigma_frames:
        full = torch.load(run.local_root / LAST, weights_only=True)
        for key in ("model", "ema", "optimizer", "scheduler", "rng", "dropout_rng"):
            torch.testing.assert_close(full[key], saved[key], atol=0, rtol=0)
        wrong = cfg.model_copy(update={"noise_sigma_frames": 0.0})
        for checkpoint, final in [(LAST, True), (RECOVERY[1], False)]:
            with pytest.raises(ValueError, match="Incompatible checkpoint"):
                restore(
                    run.local_root / checkpoint, wrong, data, "trial", CPU, final=final
                )


def test_legacy_checkpoint_and_exact_original_fm_objective(
    files, tmp_path: Path
) -> None:
    from src.tasks.mono_scene_fm.models.state import noise
    from src.tasks.mono_scene_fm.training.objective import flow_loss
    from src.utils.paths import PROJECT_ROOT

    data = load_dataset(*files, smoke=True)
    cfg = config("smoke", ema_decay=0.9, schedule="constant")
    run = LocalArtifactStore(tmp_path / "v1")
    train(cfg, data, run, "v1", CPU)
    doc = torch.load(run.local_root / LAST, weights_only=True)
    keys = json.loads(
        (PROJECT_ROOT / "src/tasks/mono_scene_fm/configs/fm_d384_l6.json").read_text()
    )
    doc["config"] = {k: doc["config"][k] for k in keys}
    del doc["dropout_rng"]
    path = tmp_path / "legacy.ckpt"
    torch.save(doc, path)
    model, stats, saved = restore(path, cfg, data, "v1", CPU)
    reproduce(model, stats, data.train, saved)
    e = data.train[0]
    actual = flow_loss(model, e, stats, torch.Generator().manual_seed(61))
    rng = torch.Generator().manual_seed(61)
    x = stats.normalize(e.target())
    eps = noise(e.frames, rng)
    tau = torch.randn((), generator=rng).sigmoid()
    velocity = Scene(*(b - a for a, b in zip(eps, x, strict=True)))
    state = Scene(*(a + tau * v for a, v in zip(eps, velocity, strict=True)))
    pred = model(state, tau, model.condition(e.features, e.frames))
    terms = [
        ((p.float() - v).square().mean(-1) * w).sum() / w.sum().clamp_min(1)
        for p, v, w in zip(pred, velocity, e.weights(), strict=True)
    ]
    torch.testing.assert_close(
        actual["total"], torch.stack(terms).sum(), atol=0, rtol=0
    )


def test_streams_use_the_same_pinned_rows_pts_and_shape(files, tmp_path: Path) -> None:
    from src.tasks.mono_scene_fm.configuration.flow import FeatureSpec
    from src.tasks.mono_scene_fm.features.store import check_example
    from src.tasks.mono_scene_fm.training.features import Stream

    src, cache, teacher = files
    other = tmp_path / "vit"
    identity = dict(
        json.loads((cache / "version.json").read_text())["identity"], version=other.name
    )
    version = bind_version(other, identity)
    records = []
    for row in src.rows:
        e = example(row["clip"], row["frames"], "train")
        meta = metadata(row, src.read(row), identity)
        meta["shape"][-1] = 8
        info = json.loads((cache / e.name / "meta.json").read_text())
        save_example(
            other, torch.ones(*meta["shape"], dtype=torch.bfloat16), dict(info, **meta)
        )
        records.append(check_example(other, meta))
    specs = tuple(
        FeatureSpec(version=name, backbone=MODEL, revision=REVISION, dim=d, kind=kind)
        for name, d, kind in (("v1", 2048, "lm"), ("vit", 8, "lm"))
    )
    data = load_dataset(src, (cache, other), teacher, smoke=True, specs=specs)
    assert [tuple(x.shape) for x in data.train[0].features] == [
        (2, 14, 24, 2048),
        (2, 14, 24, 8),
    ]
    manifest = dict(
        schema_version=1,
        input_manifest_sha256=INPUT_SHA,
        identity=identity,
        version_sha256=version,
        examples=records,
    )
    save_json(manifest, other / "manifest.json")
    Stream(src, other, specs[1], False)
    records[0]["shape"][-1] = 7
    save_json(manifest, other / "manifest.json")
    with pytest.raises(ValueError, match="dimensions"):
        Stream(src, other, specs[1], False)
    with pytest.raises(ValueError, match="backbone"):
        Stream(src, other, specs[1].model_copy(update={"revision": "a" * 40}), True)
    records[0]["shape"][-1] = 8
    save_json(manifest, other / "manifest.json")
    meta_path = other / records[0]["meta"]
    doc = json.loads(meta_path.read_text())
    doc["pts"][1] += 1
    save_json(doc, meta_path)
    meta_path.with_suffix(".sha256").write_text(file_sha256(meta_path))
    with pytest.raises(ValueError, match="metadata"):
        load_dataset(src, (cache, other), teacher, smoke=True, specs=specs)


def test_endpoint_compares_clean_state_in_all_methods(
    files, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.mono_scene_fm.evaluation.diagnostics import endpoint

    data = load_dataset(*files, smoke=True)
    e = data.train[0]
    stats = statistics(data.train)
    truth = stats.normalize(e.target())
    for method in ("fm", "diffusion", "regression"):
        cfg = config("production", ema_decay=None, schedule="cosine").model_copy(
            update=dict(
                method=method, tau=None if method == "regression" else "zero_mix"
            )
        )
        model = Velocity(cfg).eval()

        def oracle(state, s, cond, kind=method):
            assert s.item() == 0
            if kind == "fm":
                return Scene(*(t - a for t, a in zip(truth, state, strict=True)))
            return truth

        monkeypatch.setattr(model, "forward", oracle)
        doc = endpoint(model, stats, e, e.features)
        assert max(doc["real"].values()) < 1e-10
        assert doc["constant"]["ball"] > 0


def development_data(src: Example) -> Dataset:
    from dataclasses import replace

    def split(count, part):
        return [
            replace(
                src,
                row=dict(src.row, split=part, clip=f"clip_{i:03d}", camera=f"cam{j}"),
            )
            for i in range(count)
            for j in range(4)
        ]

    return Dataset(split(44, "train"), split(11, "val"), dict(smoke=False))


def test_fixed_times_share_the_noise_and_see_the_mixed_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tasks.mono_scene_fm.evaluation.diagnostics import (
        TIMES,
        fixed_time_errors,
        fixed_times,
    )
    from src.tasks.mono_scene_fm.models.process import Process

    e = example("clip_001", 5, "train")
    model = Velocity(config("smoke", ema_decay=None, schedule="constant")).eval()
    stats = statistics([e, example("clip_002", 4, "train")])
    x = stats.normalize(e.target())
    noise = Process(model.cfg).initial(5, torch.Generator().manual_seed(0))
    seen = []

    def field(state, time, cond):
        seen.append(float(time))
        for value, start, end in zip(state, noise, x, strict=True):
            torch.testing.assert_close(value, start + time * (end - start))
        # The true velocity, except that the ball is off by two.
        ball, *others = (end - start for start, end in zip(noise, x, strict=True))
        return Scene(ball + 2, *others)

    monkeypatch.setattr(model, "forward", field)
    for s in TIMES:
        errors = fixed_time_errors(model, stats, e, s)
        assert set(errors) == {"plain/velocity", "plain/clean"}
        velocity, clean = errors["plain/velocity"], errors["plain/clean"]
        assert velocity["ball"] == pytest.approx(4)
        # The remaining way to the clean scene scales the error.
        assert clean["ball"] == pytest.approx(4 * (1 - s) ** 2, abs=1e-6)
        assert max(v for k, v in velocity.items() if k != "ball") < 1e-9
    assert seen == [0, 0.25, 0.5, 0.75, 0.875, 0.9375]
    report = fixed_times(model, stats, development_data(e))
    for split, views in (("train", 11), ("val", 44)):
        half = report[split]["0.5"]["plain/clean"]
        assert (half["views"], half["mean"]["ball"]) == (views, pytest.approx(1))
    with pytest.raises(ValueError, match="eval mode"):
        fixed_time_errors(model.train(), stats, e, 0.5)


def test_fixed_time_errors_are_the_velocity_losses_of_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tasks.mono_scene_fm.evaluation.diagnostics import fixed_time_errors
    from src.tasks.mono_scene_fm.models.process import Process
    from src.tasks.mono_scene_fm.training.objective import flow_loss

    monkeypatch.chdir(tmp_path)
    feedback_body(tmp_path, monkeypatch)
    cfg, src = _vjepa_example("e029-vjepa-comb")
    stats = statistics([src])
    torch.manual_seed(42)
    model = Velocity(cfg).eval()
    assert model.ball_error is not None
    torch.nn.init.ones_(model.ball_error.weight)
    monkeypatch.setattr(Process, "time", lambda *_: torch.tensor(0.75))
    found = fixed_time_errors(model, stats, src, 0.75)
    assert found["plain/velocity"]["ball"] != found["feedback/velocity"]["ball"]
    for name, feedback in (("plain", False), ("feedback", True)):
        rng = torch.Generator().manual_seed(0)
        with torch.no_grad():
            terms = flow_loss(model, src, stats, rng, feedback=feedback)
        shared = terms.keys() & found[f"{name}/velocity"].keys()
        assert {"ball", "pelvis"} <= shared
        for key in shared - {"total", "static"}:  # the loss weights the static part
            assert found[f"{name}/velocity"][key] == pytest.approx(terms[key].item())


def test_development_evaluation_and_fixed_controls(tmp_path: Path) -> None:
    from src.tasks.mono_scene_fm.evaluation.compare import compare
    from src.tasks.mono_scene_fm.evaluation.diagnostics import evaluate_development

    src = example("clip_001", 3, "train")
    data = development_data(src)
    cfg = config("production", ema_decay=None, schedule="constant").model_copy(
        update={"method": "regression", "tau": None}
    )
    model = Velocity(cfg).eval()
    stats = statistics([src, example("clip_002", 4, "train")])
    output = tmp_path / "evaluation"
    result = evaluate_development(model, stats, data, mini_body(tmp_path), output)
    assert result["development_only"]
    assert set(result["s0"]) == {"train", "val"}
    assert "pelvis_motion_m" in result["seed0"]
    assert "pelvis_px" in result["wrong_video"]
    assert "smpl22_accel_mm" in result["seed0"]
    assert "pelvis_accel_ratio" in result["constant"]
    # Only the runs with a common teacher have it.
    assert not (output / "fixed_times.json").exists()
    diag = json.loads((output / "diagnostics.json").read_text())
    assert diag["pairs"]["val"]["clip_010-cam2"] == "clip_000-cam2"
    assert diag["s0"]["train"]["real"]["views"] == 11
    assert diag["s0"]["val"]["real"]["views"] == 11
    assert len(json.loads((output / "diversity.json").read_text())["per_seed"]) == 8
    summary = dict(
        experiment="a",
        source_sha256="a",
        source_run="one",
        config=cfg.model_dump(),
        body_sha256={},
        dataset=dict(inputs_sha256="i", teacher_sha256="t"),
        result=result,
    )
    save_json(summary, output / "summary.json")
    other = tmp_path / "other"
    other.mkdir()
    for name in ("seed0", "constant", "diagnostics"):
        (other / f"{name}.json").write_bytes((output / f"{name}.json").read_bytes())
    save_json(dict(summary, experiment="b"), other / "summary.json")
    paired = compare([other, output])
    assert paired["comparisons"]["a minus b"]["seed0"]["ball_m"]["ci95"] == [0, 0]
    diag["pairs"]["val"]["clip_010-cam2"] = "clip_001-cam2"
    save_json(diag, other / "diagnostics.json")
    with pytest.raises(ValueError, match="Mismatched"):
        compare([other, output])


@pytest.mark.parametrize("name", ["e007g", "e007h"])
def test_train_only_temporal_stats_weight_and_recovery(
    files, tmp_path: Path, name: str
) -> None:
    from src.tasks.mono_scene_fm.configuration.experiments import experiments
    from src.tasks.mono_scene_fm.training.objective import flow_loss

    data = load_dataset(*files, smoke=True)
    val = example("clip_064", 4, "val")
    val.teacher["player_position"][2] += 1e3
    data = Dataset(data.train, [val], dict(smoke=False))
    stats = statistics(data.train, temporal=True)
    assert stats.temporal_rms is not None
    with pytest.raises(ValueError, match="train"):
        statistics(data.train + [val], temporal=True)
    configs = experiments()
    dims = dict(
        width=16,
        heads=2,
        layers=1,
        updates=4,
        warmup_updates=1,
        checkpoint_every=2,
        validate_every=4,
    )
    cfg = configs[name].model_copy(update=dims)
    original = configs["e003c" if name == "e007g" else "e003d"].model_copy(update=dims)
    assert cfg.model_copy(update={"temporal_weight": 0.0}) == original
    torch.manual_seed(42)
    model = Velocity(cfg).eval()
    e = data.train[0]
    full = flow_loss(model, e, stats, torch.Generator().manual_seed(0))
    model.cfg = original
    ref = flow_loss(model, e, statistics(data.train), torch.Generator().manual_seed(0))
    zero = flow_loss(model, e, stats, torch.Generator().manual_seed(0))
    torch.testing.assert_close(zero, ref, rtol=0, atol=0)
    expected = sum(v for k, v in full.items() if k.startswith("delta")) / 6
    torch.testing.assert_close(full["temporal"], expected)
    torch.testing.assert_close(full["total"], ref["total"] + 0.5 * expected)
    run = LocalArtifactStore(tmp_path / "full")
    result = train(cfg, data, run, "train", CPU)
    assert result["final"]["grad_norm_before_clip"] > 1
    assert (
        result["feature_bytes"]
        == sum(
            a.features.nbytes
            for a in data.train
            if isinstance(a.features, torch.Tensor)
        )
        * 2
    )
    _, restored, doc = restore(run.local_root / LAST, cfg, data, "next", CPU)
    torch.testing.assert_close(restored.temporal_rms, stats.temporal_rms)
    assert doc["config"]["temporal_weight"] == 0.5
    resumed = train(
        cfg,
        data,
        LocalArtifactStore(tmp_path / "again"),
        "train",
        CPU,
        run.local_root / RECOVERY[1],
    )
    assert resumed["final"]["train"] == result["final"]["train"]


def test_preclip_norm_and_bounded_feature_lookahead(files) -> None:
    from dataclasses import replace

    from src.tasks.mono_scene_fm.training.objective import flow_loss
    from src.tasks.mono_scene_fm.training.prefetch import prefetch
    from src.tasks.mono_scene_fm.training.runner import Updater

    data = load_dataset(*files, smoke=True)
    cfg = config("production", ema_decay=None, schedule="cosine")
    stats = statistics(data.train)
    model = Velocity(cfg)
    loss = flow_loss(model, data.train[0], stats, torch.Generator().manual_seed(0))[
        "total"
    ]
    gradients = torch.autograd.grad(loss, tuple(model.parameters()))
    expected = torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients]))
    update = Updater(model, stats, torch.Generator().manual_seed(0))
    report = update.step(data.train[0])
    assert report["grad_norm_before_clip"] == pytest.approx(expected.item())
    assert (
        torch.linalg.vector_norm(
            torch.stack([p.grad.norm() for p in model.parameters()])
        )
        <= 1.00001
    )
    options = [
        replace(e, features=(e.features, torch.full((e.frames, 2, 2, 3), i)))
        for i, e in enumerate(data.train)
    ]
    order = [1, 0, 0, 1, 1, 0]
    addresses = []
    for index, (e, wait, size) in zip(
        order, prefetch(options, order, pin=False), strict=True
    ):
        assert wait >= 0 and size == sum(x.nbytes for x in options[index].features)
        torch.testing.assert_close(e.features, options[index].features)
        addresses.append(e.features[0].data_ptr())
    assert len(set(addresses)) == 2


@pytest.mark.parametrize(
    ("kind", "grid", "stride"),
    [("image", (28, 48), 1), ("video", (28, 48), 2), ("image", (32, 54), 1)],
)
def test_encoder_manifest_layout_and_timestamps(
    files, tmp_path: Path, kind, grid, stride
) -> None:
    from src.tasks.mono_scene_fm.configuration.flow import FeatureSpec
    from src.tasks.mono_scene_fm.training.features import Stream

    src, _, teacher = files
    cache = tmp_path / "encoder"
    identity = dict(
        version="encoder",
        model="encoder",
        revision="asset",
        model_files_sha256="a" * 64,
        dim=3,
        grid=list(grid),
        kind=kind,
        frame_stride=stride,
        frozen=dict(trainable=0, training_modules=0),
    )
    version = bind_version(cache, identity)
    specs = (
        FeatureSpec(
            version="encoder",
            backbone="encoder",
            revision=None,
            kind=kind,
            dim=None,
            grid=grid,
            frame_stride=stride,
        ),
    )
    records = []
    for row in src.rows:
        n = row["frames"]
        meta = metadata(row, src.read(row), identity)
        meta["shape"] = [(n + stride - 1) // stride, *grid, 3]
        if stride == 1:
            meta["patch_center_s"] = (np.arange(n) / 30).tolist()
        save_example(cache, torch.ones(meta["shape"], dtype=torch.bfloat16), meta)
        key = f"{row['clip']}-cam0"
        records.append(
            dict(
                clip=row["clip"],
                camera="cam0",
                split="train",
                file=f"{key}/features.safetensors",
                meta=f"{key}/meta.json",
                sha256=file_sha256(cache / key / "features.safetensors"),
                meta_sha256=file_sha256(cache / key / "meta.json"),
                shape=meta["shape"],
            )
        )
    partial = load_dataset(src, cache, teacher, smoke=True, specs=specs)
    assert partial.specs[0].dim == 3 and partial.specs[0].revision == "asset"
    manifest = dict(
        schema_version=1,
        identity=identity,
        input_manifest_sha256=INPUT_SHA,
        version_sha256=version,
        examples=records,
    )
    save_json(manifest, cache / "manifest.json")
    full = load_dataset(src, cache, teacher, smoke=True, specs=specs)
    assert isinstance(full.train[1].features, torch.Tensor)
    assert full.train[1].features.shape == ((3 + stride - 1) // stride, *grid, 3)
    with pytest.raises(ValueError, match="grid"):
        Stream(src, cache, specs[0].model_copy(update={"grid": grid[::-1]}), False)
    with pytest.raises(ValueError, match="stride"):
        Stream(
            src, cache, specs[0].model_copy(update={"frame_stride": 3 - stride}), False
        )
    meta_path = cache / records[0]["meta"]
    doc = json.loads(meta_path.read_bytes())
    doc["patch_center_s"][0] += 0.01
    save_json(doc, meta_path)
    meta_path.with_suffix(".sha256").write_text(file_sha256(meta_path))
    with pytest.raises(ValueError, match="metadata"):
        load_dataset(src, cache, teacher, smoke=True, specs=specs)


def test_probe_uses_same_targets_for_single_encoders_and_partial_versions(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from src.tasks.mono_scene_fm.configuration.flow import FeatureSpec
    from src.tasks.mono_scene_fm.evaluation.probe import cell_ids, probe, targets

    base = example("clip_000", 4, "train")
    locations = targets(base, 24)
    keys = set()
    for grid, step, kind in [
        ((14, 24), 2, "lm"),
        ((28, 48), 1, "image"),
        ((28, 48), 2, "video"),
        ((32, 54), 1, "image"),
    ]:
        spec = FeatureSpec(
            version="one",
            backbone="test",
            revision=REVISION,
            dim=3,
            kind=kind,
            grid=grid,
            frame_stride=step,
        )
        x = torch.zeros(spec.shape(4), dtype=torch.bfloat16)
        for channel, points in enumerate(locations):
            ids = cell_ids(points[0], grid)
            x[0].view(-1, 3)[ids, channel] = 1
        sample = replace(base, features=x)
        val = replace(sample, row=dict(sample.row, split="val", clip="clip_001"))
        data = Dataset(
            [sample], [val], dict(probe=["clip_000", "clip_001"], smoke=False), (spec,)
        )
        report = probe(data, CPU)
        keys.add(report["points_sha256"])
        assert ("mean_2x2" in report) == (grid == (28, 48))
        for name in ["native"] + (["mean_2x2"] if grid == (28, 48) else []):
            for target, count in (("pelvis", 4), ("ball", 1)):
                assert report[name][target]["prior"]["points"] == count
                assert report[name][target]["feature"]["within_32px"] == 1.0
        with pytest.raises(ValueError, match="split"):
            train(
                config("production", ema_decay=None, schedule="constant"),
                data,
                LocalArtifactStore(tmp_path / "bad"),
                "v2",
                CPU,
            )
    assert len(keys) == 1


@pytest.mark.parametrize("view", ["side", "camera"])
def test_progress_h264_has_synchronized_tracks(tmp_path: Path, view: str) -> None:
    from src.tasks.mono_scene_fm.visualization.progress import render

    e = example("clip_001", 5, "val")
    motion = mini_body(tmp_path)(e.target())
    rgb: np.ndarray = np.zeros((e.frames, 448, 768, 3), dtype=np.uint8)
    from src.tasks.mono_scene_fm.skeleton.store import Skeleton

    joints = torch.zeros(e.frames, 4, 17, 4)
    joints[0, 0, 5:7] = torch.tensor(
        [[120.0, 100.0, 1.0, 1.0], [200.0, 100.0, 1.0, 1.0]]
    )
    pose = Skeleton(joints, torch.zeros(3, 7)) if view == "camera" else None
    result = render(
        tmp_path, view, e.camera(), rgb, e.teacher, motion, [("run", motion)], pose
    )
    assert result["videos"]["teacher"]["sha256"] == result["videos"]["run"]["sha256"]
    assert not rgb.any()
    assert set(result["videos"]) == {"input", "teacher", "run"} | (
        {"input_skeleton"} if pose else set()
    )
    for name in result["videos"]:
        path = tmp_path / f"{name}.mp4"
        assert 0 < path.stat().st_size <= 2_000_000
        with av.open(str(path)) as container:
            (stream,) = container.streams.video
            assert (
                stream.codec_context.name,
                stream.width,
                stream.height,
                stream.average_rate,
            ) == ("h264", 576, 336, 30)
            frames = list(container.decode(stream))
            assert len(frames) == e.frames
            if name == "input_skeleton":
                assert frames[0].to_ndarray(format="rgb24").max() > 100
                assert frames[1].to_ndarray(format="rgb24").max() < 50
            assert all(f.pts * f.time_base * 30 == k for k, f in enumerate(frames))


def _fake_registration(monkeypatch):
    from unittest.mock import Mock

    runtime = Mock()
    runtime.cudaHostRegister.return_value = runtime.cudaHostUnregister.return_value = 0
    monkeypatch.setattr(torch.cuda, "cudart", lambda: runtime)
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    return runtime


def test_resident_matches_host_and_cross_placement_resume(
    files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from src.tasks.mono_scene_fm.configuration.experiments import experiments
    from src.tasks.mono_scene_fm.training.data import verify_dataset
    from src.tasks.mono_scene_fm.training.pinned import share_train
    from src.tasks.mono_scene_fm.training.placement import (
        PreparedData,
        resident_storage,
    )

    cfg = experiments()["e003c"].model_copy(
        update=dict(
            width=16,
            heads=2,
            layers=1,
            updates=4,
            warmup_updates=1,
            checkpoint_every=2,
            validate_every=2,
        )
    )
    spec = cfg.features[0].model_copy(update={"version": files[1].name})
    cfg = cfg.model_copy(update={"features": (spec,)})
    pair = verify_dataset(*files, smoke=True, specs=cfg.features)
    first = pair.train[0]
    val = replace(first, row={**first.row, "split": "val"})
    verified = replace(pair, val=[val], identity={**pair.identity, "smoke": False})
    host = load_dataset(*files, smoke=True, specs=cfg.features)
    host = replace(host, identity=verified.identity, val=[val.open()])
    required = sum(
        e.features.nbytes for e in host.train if isinstance(e.features, torch.Tensor)
    )
    with pytest.raises(
        MemoryError, match=f"{required} bytes, {required - 1} bytes free"
    ):
        resident_storage(verified, CPU, required - 1)
    rng = torch.get_rng_state()
    storage = resident_storage(verified, CPU, required)
    cached = PreparedData(verified, storage, 0, required)
    shared = cached.open()
    assert torch.equal(rng, torch.get_rng_state())
    assert storage.dtype == torch.bfloat16 and storage.nbytes == required
    assert shared.identity == host.identity
    assert shared.resident and not host.resident
    for a, b in zip(shared.train, host.train, strict=True):
        assert isinstance(a.features, torch.Tensor)
        assert a.features.untyped_storage().data_ptr() == storage.data_ptr()
        torch.testing.assert_close(a.features, b.features, atol=0, rtol=0)
    grid = shared.val[0].features
    assert isinstance(grid, torch.Tensor) and grid.device == CPU
    assert grid.untyped_storage().data_ptr() != storage.data_ptr()
    runs = [
        LocalArtifactStore(tmp_path / name) for name in ("host", "resident", "resumed")
    ]
    baseline = train(cfg, host, runs[0], "same", CPU)
    result = train(cfg, shared, runs[1], "same", CPU)
    train(cfg, shared, runs[2], "same", CPU, runs[0].local_root / RECOVERY[1])
    assert baseline["feature_bytes"] == 2 * required
    assert result["feature_bytes"] == result["prefetch_wait_seconds"] == 0

    def trace(run: LocalArtifactStore):
        log = run.local_root / "logs/version_0/metrics.jsonl"
        return [
            (r["name"], r["train"], r.get("val"), r["grad_norm_before_clip"])
            for r in map(json.loads, log.read_text().splitlines())
        ]

    assert trace(runs[0]) == trace(runs[1])
    assert trace(runs[0])[2:] == trace(runs[2])
    original = torch.load(runs[0].local_root / LAST, weights_only=True)

    runtime = _fake_registration(monkeypatch)
    with share_train(verified, CPU) as (region, elapsed):
        bank = PreparedData(
            verified, None, 0, None, region=region, parent_register_seconds=elapsed
        )
        with bank.worker(CPU) as (pinned, info):
            assert pinned.pinned and not pinned.resident
            assert info["shared_train_bytes"] == required
            assert info["worker_register_seconds"] >= 0
            assert info["feature_placement"] == "pinned"
            for name, resume in (
                ("pinned", None),
                ("pinned-resume", runs[1].local_root / RECOVERY[1]),
            ):
                store = LocalArtifactStore(tmp_path / name)
                report = train(cfg, pinned, store, "same", CPU, resume)
                runs.append(store)
                assert trace(store) == trace(runs[0])[2 if resume else 0 :]
                assert report["feature_bytes"] == required * (1 if resume else 2)
                assert report["transfer_seconds"] > 0
    assert (
        runtime.cudaHostRegister.call_count
        == runtime.cudaHostUnregister.call_count
        == 2
    )
    assert region.file.closed
    for run in runs[1:]:
        saved = torch.load(run.local_root / LAST, weights_only=True)
        assert original["config"] == saved["config"]
        assert original["dataset"] == saved["dataset"]
        for key in ("model", "ema", "optimizer", "scheduler", "rng", "dropout_rng"):
            torch.testing.assert_close(original[key], saved[key], atol=0, rtol=0)


def _shared_reader(prepared, gate, fail: bool, output: Path) -> None:
    import os

    with pytest.MonkeyPatch.context() as patch:
        if prepared.region is None:
            assert prepared.storage.is_shared()
        else:
            _fake_registration(patch)
            assert os.fstat(prepared.region.file.fileno()).st_nlink == 0
        with prepared.worker(CPU) as (data, _):
            gate.wait()
            if fail:
                os._exit(17)  # Simulate a process dying without any Python cleanup.
            torch.save([e.features.clone() for e in data.train], output)


@pytest.mark.parametrize("pinned", [False, True])
def test_spawn_keeps_parent_features_after_abnormal_exit(
    files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pinned: bool
) -> None:
    import multiprocessing as mp
    import os
    from contextlib import ExitStack

    from src.tasks.mono_scene_fm.scripts.group import parse_jobs, supervise
    from src.tasks.mono_scene_fm.training.data import verify_dataset
    from src.tasks.mono_scene_fm.training.pinned import share_train
    from src.tasks.mono_scene_fm.training.placement import (
        PreparedData,
        resident_storage,
        spawn_and_join,
    )

    verified = verify_dataset(*files, smoke=True)
    expected = resident_storage(verified, CPU, 10**8)
    with ExitStack() as resources:
        if pinned:
            _fake_registration(monkeypatch)
            region, _ = resources.enter_context(share_train(verified, CPU))
            assert os.fstat(region.file.fileno()).st_nlink == 0
            prepared = PreparedData(verified, None, 0, None, region=region)
        else:
            prepared = PreparedData(verified, expected.clone(), 0, None)
        # Neither child should reopen train grids after the parent has staged them.
        for row in verified.train:
            row.files[0].path.unlink()
        gate = mp.get_context("spawn").Barrier(2, timeout=30)
        target = tmp_path / "survivor.pt"

        def launch(job):
            return spawn_and_join(
                _shared_reader, prepared, gate, job.name == "e003a", target
            )

        statuses = supervise(parse_jobs(["e003a", "e003b"], "train-group"), 2, launch)
        assert [r["returncode"] for r in statuses] == [17, 0]
        surviving = torch.load(target, weights_only=True)
        assert torch.equal(torch.cat([t.flatten() for t in surviving]), expected)
        current = region.tensor() if pinned else prepared.storage
        assert current is not None and torch.equal(current, expected)
        del current
    if pinned:
        assert region.file.closed


def test_resident_timing_uses_s2_only_and_host_detects_replaced_grid(
    files, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from contextlib import nullcontext
    from dataclasses import replace
    from unittest.mock import Mock

    from src.tasks.mono_scene_fm.configuration.experiments import experiments
    from src.tasks.mono_scene_fm.scripts import flow
    from src.tasks.mono_scene_fm.training import benchmark, timing
    from src.tasks.mono_scene_fm.training.data import verify_dataset
    from src.tasks.mono_scene_fm.training.placement import (
        PreparedData,
        resident_storage,
    )

    source, cache, _ = files
    original = experiments()["e003c"]
    spec = original.features[0].model_copy(update={"version": cache.name})
    cfg = original.model_copy(
        update=dict(width=16, heads=2, layers=1, features=(spec,))
    )
    verified = verify_dataset(*files, smoke=True, specs=cfg.features)
    extra = replace(
        verified.train[0], row={**verified.train[0].row, "clip": "clip_001"}
    )
    verified = replace(
        verified, train=[extra, *verified.train], identity=dict(smoke=False)
    )
    storage = resident_storage(verified, CPU, 10**8)
    source.rows.extend(dict(split="train", frames=3) for _ in range(174))
    monkeypatch.setattr(timing, "PAIRS", 4)
    monkeypatch.setattr(flow, "gpu_device", lambda: CPU)
    monkeypatch.setattr(benchmark, "experiments", lambda: {"e003c": cfg})
    monkeypatch.setattr(benchmark, "sdpa_kernel", lambda _: nullcontext())
    prepared = PreparedData(verified, storage, 0, 10**8)
    benchmark._worker(0, "e003c", tmp_path, Mock(), Mock(), source, prepared, False)
    measurements = json.loads((tmp_path / "0.json").read_text())
    assert measurements["loaded_train_examples"] == 3
    assert measurements["train_examples"] == 176
    assert list(measurements["examples"]) == ["clip_057-cam0", "clip_035-cam0"]
    assert measurements["feature_bytes"] == measurements["prefetch_wait_seconds"] == 0
    path = extra.files[0].path
    newer = path.with_suffix(".new")
    newer.write_bytes(path.read_bytes())
    newer.replace(path)
    with pytest.raises(ValueError, match="changed after verification"):
        verified.open()


def feedback_body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Body:
    from src.tasks.mono_scene_fm.models import feedback

    body = mini_body(tmp_path)
    asset = tmp_path / "ckpt/body_models/smplx/SMPLX_NEUTRAL.npz"
    asset.parent.mkdir(parents=True)
    (tmp_path / "model.npz").rename(asset)
    monkeypatch.setattr(feedback, "SMPL_SHA", file_sha256(asset))
    return body


def test_skeleton_only_feedback_train_restore_and_evaluate(tmp_path, monkeypatch):
    from dataclasses import replace

    from src.tasks.mono_scene_fm.configuration.experiments import experiments
    from src.tasks.mono_scene_fm.evaluation.diagnostics import evaluate_development
    from src.tasks.mono_scene_fm.skeleton.store import Skeleton

    monkeypatch.chdir(tmp_path)
    body = feedback_body(tmp_path, monkeypatch)
    cfg = experiments()["e010d-fm"].model_copy(
        update=dict(width=16, heads=2, layers=1, steps=2, updates=4, warmup_updates=1)
    )
    src = example("clip_001", 3, "train")
    camera = torch.tensor(
        np.column_stack([src.table[k] for k in ("K", "R", "t")])
    ).float()
    joints = torch.zeros(3, 4, 17, 4)
    joints[:, :, 5:] = torch.tensor([380.0, 200.0, 0.9, 1.0])
    data = development_data(replace(src, features=(), pose=Skeleton(joints, camera)))
    data.identity["skeleton_sha256"] = "synthetic"
    cfg = data.bind(cfg)
    store = LocalArtifactStore(tmp_path / "run")
    train(cfg, data, store, "train", CPU)
    logs = (store.local_root / "logs/version_0/metrics.jsonl").read_text().splitlines()
    assert {json.loads(line)["feedback"] for line in logs} == {False, True}
    model, stats, _ = restore(store.local_root / LAST, cfg, data, "eval", CPU)
    output = tmp_path / "eval"
    result = evaluate_development(model, stats, data, body, output)
    assert result["generation_weights"] == "ema"
    assert result["wrong_video"] is None
    assert set(result["s0"]["val"]) == {"real", "constant"}
    assert np.isfinite(result["seed0"]["pelvis_m"])
    assert len(list((output / "predictions").glob("*.npz"))) == 44
    diag = json.loads((output / "diagnostics.json").read_text())
    assert diag["pairs"] == {"train": {}, "val": {}}


@pytest.mark.parametrize(
    "name",
    [
        "e009k",
        "e009l",
        "e009m-fm",
        "e009m-diffusion",
        "e010a-fm",
        "e010b-diffusion",
        "e010c-fm",
        "e010d-fm",
        "e012a-fm",
        "e012b-fm",
        "e012b-diffusion",
        "e012c-fm",
    ],
)
def test_skeleton_update_and_teacher_free_sampling(name, tmp_path, monkeypatch):
    from dataclasses import replace

    from src.tasks.mono_scene_fm.configuration.experiments import experiments
    from src.tasks.mono_scene_fm.inference.euler import generate_many
    from src.tasks.mono_scene_fm.models.process import Process
    from src.tasks.mono_scene_fm.skeleton.store import Skeleton
    from src.tasks.mono_scene_fm.training.objective import flow_loss

    monkeypatch.chdir(tmp_path)
    cfg = experiments()[name].model_copy(
        update=dict(width=32, heads=2, layers=1, steps=3)
    )
    if cfg.feedback_limit:
        feedback_body(tmp_path, monkeypatch)
    model = Velocity(cfg, tmp_path / "ckpt")
    e = example("clip_001", 4, "train")
    stats = statistics([e], temporal=bool(cfg.temporal_weight))
    camera = torch.from_numpy(
        np.column_stack([e.table[k] for k in ("K", "R", "t")])
    ).float()
    joints = torch.zeros(4, 4, 17, 4)
    if cfg.visual or cfg.feedback_limit:
        joints[0, 0, 5:] = torch.tensor([380.0, 200.0, 0.9, 1.0])
    if not cfg.visual:
        assert not hasattr(model, "visual") and all(
            layer.cross is None for layer in model.layers
        )
        with pytest.raises(ValueError, match="feature grids"):
            model.condition(e.features, 4, Skeleton(joints, camera))
        e = replace(e, features=())
    pose = Skeleton(joints, camera)
    points = None
    if cfg.ball_2d:
        # The fourth frame is outside the teacher interval. The middle two are missing.
        assert e.teacher["ball_weight"].tolist() == [1, 1, 1, 0]
        points = torch.tensor(
            [
                [352.0, 400.0, 0.8, 1],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 0.9, 1.0],
            ]
        )
        with pytest.raises(ValueError, match="detections"):
            model.condition(e.features, 4, pose)
        with pytest.raises(ValueError, match="timing"):
            model.condition(e.features, 4, pose, points[:3])
    e = replace(e, pose=pose, ball_2d=points)
    calls = []

    def remember(module, args, output):
        calls.append((*args, output, torch.is_grad_enabled()))

    model.register_forward_hook(remember)
    rng = torch.Generator().manual_seed(cfg.seed)
    loss = flow_loss(model, e, stats, rng, feedback=bool(cfg.feedback_limit))
    loss["total"].backward()
    assert model.pose is not None
    assert model.pose.weight.grad is not None and torch.isfinite(loss["total"])

    def check_pair(index):
        state, s, cond, pred, _ = calls[index]
        expected = pred
        if cfg.method == "fm":
            expected = Scene(
                *(x + (1 - s) * y for x, y in zip(state, pred, strict=True))
            )
        expected_cond = model.feedback(cond, stats.decode(expected))
        torch.testing.assert_close(calls[index + 1][2].error, expected_cond.error)
        torch.testing.assert_close(
            calls[index + 1][2].ball_error, expected_cond.ball_error
        )

    if cfg.feedback_limit:
        assert [args[-1] for args in calls] == [False, True]
        assert model.error is not None and model.fk is not None
        assert model.error.weight.grad is not None
        assert not calls[1][2].error.requires_grad
        check_pair(0)
        # Both passes see the same draw, including the E010a temporal filter.
        path = Process(cfg)
        reference = torch.Generator().manual_seed(cfg.seed)
        eps = path.initial(e.frames, reference)
        time = path.time(reference)
        state, _ = path.training_pair(stats.normalize(e.target()), eps, time)
        assert torch.equal(rng.get_state(), reference.get_state())
        for inputs, s, *_ in calls:
            torch.testing.assert_close(inputs, state, atol=0, rtol=0)
            assert torch.equal(s, time)
        first, second = calls[0][3], calls[1][3]
        assert not any(x.requires_grad for x in first)
        assert all(x.requires_grad for x in second)
        assert not torch.equal(first.players, second.players)
        # Replay a single pass returning just the second output. Every loss
        # (including projection and E010b temporal terms) must be identical.
        with monkeypatch.context() as patch:
            patch.setattr(model, "forward", lambda *_: second)
            replay = flow_loss(model, e, stats, torch.Generator().manual_seed(cfg.seed))
        torch.testing.assert_close(loss, replay, atol=0, rtol=0)
        assert ("temporal" in loss) == bool(cfg.temporal_weight)
        assert "projection_pelvis" in loss and "projection_ball" in loss
        # Mini skin joint 1 has rest X=1 + beta0/4, at pelvis (-2,-5,0).
        gt = e.target()
        limbs = model.fk(gt)
        torch.testing.assert_close(limbs[0, 0, 6], torch.tensor([0.0, -5.0, 0.0]))
        teacher_cond = model.feedback(calls[0][2], gt)
        assert teacher_cond.error is not None
        if cfg.ball_2d:
            assert points is not None and model.detection is not None
            assert (
                model.detection.weight.grad is not None
                and model.detection.weight.grad.abs().sum() > 0
            )
            torch.testing.assert_close(
                calls[0][2].ball_embedding, model.detection(points / model.pose_scale)
            )
            assert (model.ball_error is not None) == cfg.ball_feedback
            if cfg.ball_feedback:
                assert (
                    model.ball_error is not None
                    and model.ball_error.weight.grad is not None
                )
                assert calls[0][2].ball_error[:, :2].count_nonzero() == 0
                assert not calls[1][2].ball_error.requires_grad
                assert not calls[1][2].ball_error[1:3].any()
                assert teacher_cond.ball_error is not None
                torch.testing.assert_close(
                    teacher_cond.ball_error,
                    torch.tensor(
                        [
                            [1.0, -4.0, 1.0, 0.0, 1.0],
                            [0.0] * 5,
                            [0.0] * 5,
                            [4.0, 4.0, 1.0, 0.0, 1.0],
                        ]
                    ),
                )
                behind = gt._replace(ball=torch.full_like(gt.ball, -100))
                back = model.feedback(calls[0][2], behind).ball_error
                assert (
                    back is not None and not back[:, :2].any() and not back[1:3].any()
                )
                assert back[0, 3] == 1
            else:
                assert teacher_cond.ball_error is None
        else:
            assert model.detection is model.ball_error is None
        torch.testing.assert_close(
            teacher_cond.error[0, 0, 30:32], torch.tensor([4.0, -76.0]) / 32
        )
    calls.clear()
    grids = e.features
    del e
    samples = generate_many(
        model.eval(), stats, grids, 4, [7, 7], pose=pose, ball_2d=points
    )
    assert torch.equal(samples[0].ball, samples[1].ball)
    assert len(calls) == 6
    assert torch.equal(samples[0].players, samples[1].players)
    if cfg.feedback_limit:
        for start in (0, 3):
            assert not calls[start][2].error[..., 4::5].any()
            if cfg.ball_feedback:
                assert not calls[start][2].ball_error[:, 4].any()
                assert calls[start + 1][2].ball_error[-1, 4] == 1
            for i in (start, start + 1):
                check_pair(i)
                values = calls[i + 1][2].error.reshape(4, 4, 12, 5)
                assert not values[1:, :, :, :3].any() and values[..., 4].all()


def test_pinned_worker_times_full_epoch_without_s2_repetition(
    files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import ExitStack, nullcontext
    from dataclasses import replace
    from unittest.mock import Mock

    from src.tasks.mono_scene_fm.configuration.experiments import experiments
    from src.tasks.mono_scene_fm.scripts import flow
    from src.tasks.mono_scene_fm.training import benchmark, pinned, placement
    from src.tasks.mono_scene_fm.training.data import verify_dataset
    from src.tasks.mono_scene_fm.training.runner import Updater, order_at

    runtime = _fake_registration(monkeypatch)
    monkeypatch.setattr(
        placement,
        "budget",
        lambda sizes, n: pinned.check_capacity(
            sum(map(pinned.mapped_bytes, sizes)), n, 376 * 10**9
        ),
    )
    original = experiments()["e003c"]
    spec = original.features[0].model_copy(update={"version": files[1].name})
    cfg = original.model_copy(
        update=dict(width=16, heads=2, layers=1, features=(spec,))
    )
    pair = verify_dataset(*files, smoke=True, specs=cfg.features)
    train = [
        replace(
            pair.train[i % 2], row={**pair.train[i % 2].row, "clip": f"clip_{i:03}"}
        )
        for i in range(5)
    ]
    data = replace(pair, train=train, identity=dict(smoke=False))
    monkeypatch.setattr(placement, "VideoInputs", Mock(return_value=files[0]))
    verify = Mock(return_value=data)
    monkeypatch.setattr(placement, "verify_dataset", verify)
    monkeypatch.setattr(flow, "gpu_device", lambda: CPU)
    monkeypatch.setattr(benchmark, "experiments", lambda: {"e003c": cfg})
    monkeypatch.setattr(benchmark, "sdpa_kernel", lambda _: nullcontext())
    order = []
    previous = Updater.step

    def capture(self, example, **kwargs):
        order.append(example.name)
        return previous(self, example, **kwargs)

    monkeypatch.setattr(Updater, "step", capture)
    with ExitStack() as resources:
        source, group = placement.prepare_group(
            ["e003a", "e003c"],
            "v1",
            "pinned",
            timing=True,
            parallel=2,
            resources=resources,
        )
        assert group["e003a"] is group["e003c"]
        verify.assert_called_once()
        assert not verify.call_args.kwargs["smoke"]
        benchmark._worker(
            0, "e003c", tmp_path, Mock(), Mock(), source, group["e003c"], False
        )
        assert runtime.cudaHostRegister.call_count == 2
        assert runtime.cudaHostUnregister.call_count == 1
    assert runtime.cudaHostUnregister.call_count == 2
    result = json.loads((tmp_path / "0.json").read_text())
    assert result["updates"] - result["excluded_updates"] == 5
    assert order[4:] == [f"clip_{order_at(i, 5, cfg.seed):03}-cam0" for i in range(5)]
    assert result["train_examples"] == result["loaded_train_examples"] == 5
    assert (
        result["feature_bytes"]
        == result["shared_train_bytes"]
        == 2 * sum(data.train_sizes())
    )
    assert (
        result["worker_register_seconds"] >= 0 and result["prefetch_wait_seconds"] >= 0
    )
    assert result["transfer_gb_per_s"] == pytest.approx(
        result["feature_bytes"] / 1e9 / result["transfer_seconds"]
    )
    assert result["effective_gb_per_s"] == pytest.approx(
        result["feature_bytes"] / 1e9 / (result["end"] - result["start"])
    )


@pytest.mark.parametrize(
    ("names", "expected_checks"),
    [
        (
            [
                "e005-vjepa-fm",
                "e005-vjepa-diffusion",
                "e011-vjepa-fm",
                "e011-vjepa-diffusion",
                "e013-vjepa-fm",
            ],
            3,
        ),
        (["e015-vjepa-fm-43", "e015-vjepa-diffusion", "e015-vjepa-fm-l"], 1),
        (["e022-vjepa-contact", "e023-vjepa-reread", "e024-vjepa-fk"], 1),
        (
            [
                "e015-vjepa-fm-l",
                "e015-vjepa-fm-43",
                "e015-vjepa-diffusion",
                "e016-vjepa-fm-ai2d",
            ],
            1,
        ),
    ],
)
def test_vjepa_pinned_group_with_and_without_feedback(
    files, tmp_path, monkeypatch, names, expected_checks
):
    from contextlib import ExitStack
    from dataclasses import replace
    from unittest.mock import Mock

    from src.tasks.mono_scene_fm.configuration.experiments import experiments
    from src.tasks.mono_scene_fm.evaluation.diagnostics import evaluate_development
    from src.tasks.mono_scene_fm.scripts import flow
    from src.tasks.mono_scene_fm.training import placement
    from src.tasks.mono_scene_fm.training.data import verify_dataset

    monkeypatch.chdir(tmp_path)
    body = feedback_body(tmp_path, monkeypatch)
    runtime = _fake_registration(monkeypatch)
    source, _, teacher = files
    configs = experiments()
    (spec,) = configs[names[0]].features
    root = tmp_path / spec.version
    identity = dict(
        version=root.name,
        model=spec.backbone,
        revision="test",
        model_files_sha256="a" * 64,
        frozen=dict(trainable=0, training_modules=0),
        kind="video",
        grid=[28, 48],
        dim=1664,
        frame_stride=2,
    )
    bind_version(root, identity)
    poses = []
    for row in source.rows:
        table = source.read(row)
        meta = metadata(row, table, identity)
        save_example(root, torch.randn(meta["shape"], dtype=torch.bfloat16), meta)
        joints = torch.zeros(row["frames"], 4, 17, 4)
        joints[:, :, 5:] = torch.tensor([380.0, 200.0, 0.9, 1.0])
        camera = torch.tensor(np.column_stack([table[k] for k in ("K", "R", "t")]))
        poses.append(torch.cat((joints.flatten(), camera.float().flatten())))

    # Reuse the short S2 fixture for both modalities and one validation view.
    pair = verify_dataset(source, root, teacher, smoke=True, specs=(spec,))
    val = replace(pair.train[0], row=dict(pair.train[0].row, split="val"))
    plain = replace(pair, val=[val], identity=dict(pair.identity, smoke=False))
    posed = replace(
        plain,
        poses=torch.cat([*poses, poses[0]]),
        identity=dict(plain.identity, skeleton_sha256="synthetic"),
    )
    from src.tasks.mono_scene_fm.ball.store import AI_SHA, AI_VERSION, MANIFEST_SHA

    # Ball detections use the same pinned V-JEPA grids as the other inputs.
    frames = sum(ex.row["frames"] for ex in posed.train + posed.val)
    balls = torch.zeros(frames, 4)
    balls[::2] = torch.tensor([350.0, 210.0, 0.8, 1.0])
    detected = replace(
        posed, balls=balls, identity=dict(posed.identity, ball_sha256=MANIFEST_SHA)
    )

    class AI:
        def read(self, row, table):
            return torch.tensor([340.0, 190.0, 1.0, 1.0]).repeat(row["frames"], 1)

    def ball_store(source, *, version):
        assert version == AI_VERSION
        return AI()

    monkeypatch.setattr("src.tasks.mono_scene_fm.training.data.BallStore", ball_store)

    def verify(*args, skeleton, ball_2d, **kwargs):
        if ball_2d:
            assert skeleton
            return detected
        return posed if skeleton else plain

    monkeypatch.setattr(flow, "gpu_device", lambda: CPU)
    monkeypatch.setattr(placement, "VideoInputs", lambda _: source)
    checks = Mock(side_effect=verify)
    monkeypatch.setattr(placement, "verify_dataset", checks)
    budget = Mock(return_value={})
    monkeypatch.setattr(placement, "budget", budget)
    with ExitStack() as resources:
        _, group = placement.prepare_group(
            names, "v1", "pinned", timing=False, parallel=3, resources=resources
        )
        budget.assert_called_once_with([sum(pair.train_sizes())], 3)
        assert runtime.cudaHostRegister.call_count == 1
        assert len({id(g.region) for g in group.values()}) == 1
        assert checks.call_count == expected_checks
        versions = {configs[n].ball_version for n in names}
        assert (
            len({id(g.verified) for g in group.values()})
            == expected_checks + len(versions) - 1
        )
        if AI_VERSION in versions:
            ai = group["e016-vjepa-fm-ai2d"].verified
            assert ai.train is detected.train and ai.poses is detected.poses
            assert ai.identity["ball_version"] == AI_VERSION
            assert ai.identity["ball_sha256"] == AI_SHA
            assert ai.balls is not None and detected.balls is not None
            assert ai.balls[:, 2].eq(1).all() and detected.balls[:, 2].lt(1).all()
        for name in names:
            if not configs[name].skeleton:
                assert group[name].verified.poses is None
                continue
            store = LocalArtifactStore(tmp_path / name)
            with group[name].worker(CPU) as (data, info):
                cfg = data.bind(configs[name]).model_copy(
                    update=dict(
                        width=16,
                        heads=2,
                        layers=1,
                        steps=2,
                        updates=6,
                        warmup_updates=1,
                    )
                )
                assert data.pinned and data.train[0].pose is not None
                assert (data.train[0].ball_2d is not None) == cfg.ball_2d
                timed = time_updates(cfg, data, source, CPU)
                assert timed["feature_bytes"] == info["shared_train_bytes"]
                result = train(cfg, data, store, "train", CPU)
                assert result["feature_bytes"] == 3 * timed["feature_bytes"]
                log = (store.local_root / "logs/version_0/metrics.jsonl").read_text()
                assert {json.loads(line)["feedback"] for line in log.splitlines()} == {
                    True,
                    False,
                }
                assert ("temporal" in result["final"]["train"]) == bool(
                    cfg.temporal_weight
                )
            # Evaluation reopens the BF16 files on the host, without pinned storage.
            host = (detected if cfg.ball_2d else posed).open()
            if cfg.ball_version:
                with pytest.raises(ValueError, match="Ball configuration"):
                    host.bind(configs[name])
                with pytest.raises(ValueError, match="checkpoint"):
                    restore(store.local_root / LAST, cfg, host, "eval", CPU)
                host = posed.with_ball(source, cfg.ball_version).open()
            assert host.bind(configs[name]).features == cfg.features
            model, stats, _ = restore(store.local_root / LAST, cfg, host, "eval", CPU)
            dev = development_data(host.val[0])
            report = evaluate_development(
                model, stats, dev, body, tmp_path / f"eval-{name}"
            )
            assert report["generation_weights"] == "ema"
            assert np.isfinite(report["seed0"]["ball_m"])
            assert np.isfinite(report["wrong_video"]["pelvis_m"])


def test_records_alone_give_the_identity_of_a_run(files, tmp_path: Path) -> None:
    """A checkpoint can be opened without reading its training grids again."""
    from src.tasks.mono_scene_fm.configuration.flow import FeatureSpec
    from src.tasks.mono_scene_fm.training.data import verify_dataset

    source, _, teacher = files
    spec = FeatureSpec(
        version="grids", backbone="encoder", revision="r1", dim=8, grid=(2, 3),
        kind="video",
    )  # fmt: skip
    cache = tmp_path / spec.version
    identity = dict(
        version=spec.version, model=spec.backbone, revision=spec.revision, dim=8,
        kind="video", grid=[2, 3], frame_stride=2, model_files_sha256="b" * 64,
        frozen=dict(trainable=0, training_modules=0),
    )  # fmt: skip
    bind_version(cache, identity)
    for row in source.rows:
        meta = metadata(row, source.read(row), identity)
        grid = torch.randn(meta["shape"], dtype=torch.bfloat16)
        measured = dict(seconds=1.0, peak_allocated=0, peak_reserved=0)
        tokens = meta["shape"][0] * 6
        save_example(cache, grid, dict(meta, video_tokens=tokens, **measured))

    def verified(grids: bool):
        return verify_dataset(
            source, cache, teacher, smoke=True, specs=(spec,), grids=grids
        )

    full, records = verified(True), verified(False)
    assert records.identity == full.identity and records.specs == full.specs
    assert [e.row for e in records.train] == [e.row for e in full.train]
    assert not any(e.files for e in records.train)
    example = next(p for p in sorted(cache.iterdir()) if p.is_dir())
    grid_file = example / "features.safetensors"
    content = grid_file.read_bytes()
    grid_file.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256"):
        verified(True)
    assert verified(False).identity == full.identity
    (example / "meta.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        verified(False)


@pytest.mark.parametrize(
    "names",
    [
        ("e012a-fm", "e012b-fm", "e012b-diffusion", "e012c-fm"),
        ("e013b-fm-43", "e013c-fm-43"),
        ("e013-4b-fm",),
        ("e014-fm", "e014-fm-43", "e014-diffusion"),
    ],
)
def test_ball_group_resident_training_and_host_evaluation(
    files, tmp_path, monkeypatch, names
):
    from dataclasses import replace

    from src.tasks.mono_scene_fm.configuration.experiments import experiments
    from src.tasks.mono_scene_fm.evaluation.diagnostics import evaluate_development
    from src.tasks.mono_scene_fm.scripts import flow
    from src.tasks.mono_scene_fm.skeleton.store import Skeleton
    from src.tasks.mono_scene_fm.training import data, placement

    monkeypatch.chdir(tmp_path)
    body = feedback_body(tmp_path, monkeypatch)
    source, cache, teacher = files
    configs = {name: cfg for name, cfg in experiments().items() if name in names}
    assert set(configs) == set(names)
    if "e013-4b-fm" in configs:
        (spec,) = configs["e013-4b-fm"].features
        cache = tmp_path / spec.version
        identity = dict(
            version=spec.version,
            model=spec.backbone,
            revision=spec.revision,
            model_files_sha256="b" * 64,
            frozen=dict(trainable=0, training_modules=0),
            kind="lm",
            grid=[14, 24],
            dim=2560,
            frame_stride=2,
        )
        bind_version(cache, identity)
        for row in source.rows:
            meta = metadata(row, source.read(row), identity)
            t = meta["shape"][0]
            save_example(
                cache,
                torch.randn(meta["shape"], dtype=torch.bfloat16),
                dict(
                    **meta,
                    video_grid_thw=[[t, 28, 48]],
                    video_tokens=t * 336,
                    tokens=t * 336 + 28,
                    input_ids_sha256="f" * 64,
                    seconds=2.0,
                    peak_allocated=0,
                    peak_reserved=0,
                ),
            )
    for name, cfg in configs.items():
        specs = tuple(
            s.model_copy(update={"version": cache.name}) for s in cfg.features
        )
        configs[name] = cfg.model_copy(
            update=dict(
                features=specs,
                width=16,
                heads=2,
                layers=1,
                steps=2,
                updates=4,
                warmup_updates=1,
            )
        )

    class Poses:
        def read(self, row, table):
            camera = torch.tensor(
                np.column_stack([table[k] for k in ("K", "R", "t")])
            ).float()
            return Skeleton(torch.zeros(row["frames"], 4, 17, 4), camera)

    class Points:
        def read(self, row, table):
            points = torch.zeros(row["frames"], 4)
            points[[0, -1]] = torch.tensor([350.0, 200.0, 0.7, 1.0])
            return points

    def verify(src, roots, path, **kwargs):
        # S2-sized BF16 files, with a validation copy of the shorter example.
        pair = data.verify_dataset(src, roots, teacher, **(kwargs | dict(smoke=True)))
        assert pair.poses is not None and pair.balls is not None
        val = replace(pair.train[-1], row=dict(pair.train[-1].row, split="val"))
        frames = val.row["frames"]
        return replace(
            pair,
            val=[val],
            identity=dict(pair.identity, smoke=False),
            balls=torch.cat((pair.balls, pair.balls[-frames:])),
            poses=torch.cat((pair.poses, pair.poses[-(frames * 272 + 21) :])),
        )

    monkeypatch.setattr(data, "SkeletonStore", lambda _: Poses())
    monkeypatch.setattr(data, "BallStore", lambda _, *, version: Points())
    monkeypatch.setattr(placement, "experiments", lambda: configs)
    monkeypatch.setattr(placement, "feature_directory", lambda _: cache)
    monkeypatch.setattr(placement, "VideoInputs", lambda _: source)
    monkeypatch.setattr(placement, "verify_dataset", verify)
    monkeypatch.setattr(flow, "gpu_device", lambda: CPU)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (10**8, 10**8))
    _, prepared = placement.prepare_group(
        list(names), "v1", "gpu", timing=False, parallel=min(3, len(names))
    )
    assert (
        len(
            {id(item.storage) for item in prepared.values() if item.storage is not None}
        )
        == 1
    )
    for name, cfg in configs.items():
        shared = prepared[name]
        current = shared.open()
        assert current.bind(cfg) == cfg
        assert shared.summary()["feature_placement"] == "gpu"
        assert (shared.storage is not None) == cfg.visual
        for ex in current.train + current.val:
            assert ex.ball_2d is not None
            torch.testing.assert_close(ex.ball_2d, Points().read(ex.row, ex.table))
            assert ex.teacher["ball_weight"][-1] == 0 and ex.ball_2d[-1, 3] == 1
        store = LocalArtifactStore(tmp_path / name)
        train(cfg, current, store, "train", CPU)
        path = store.local_root / LAST
        host = shared.verified.open()
        model, stats, saved = restore(path, cfg, host, "eval", CPU)
        assert saved["dataset"]["ball_sha256"] == data.manifest_sha(None)
        assert saved["config"]["ball_visual"] == cfg.ball_visual
        if not cfg.ball_visual:
            with pytest.raises(ValueError, match="checkpoint"):
                restore(
                    path,
                    cfg.model_copy(update={"ball_visual": True}),
                    host,
                    "eval",
                    CPU,
                )
        with pytest.raises(ValueError, match="checkpoint"):
            restore(
                path,
                cfg,
                replace(host, identity=dict(host.identity, ball_sha256="other")),
                "eval",
                CPU,
            )
        report = evaluate_development(
            model, stats, development_data(host.val[0]), body, tmp_path / f"eval-{name}"
        )
        assert report["generation_weights"] == "ema"
        assert (report["wrong_video"] is not None) == cfg.visual
        for field in ("ball_m", "ball_px", "ball_depth_m", "ball_height_m"):
            assert np.isfinite(report["seed0"][field])


def _vjepa_example(name: str) -> tuple[FlowConfig, Example]:
    from dataclasses import replace

    from src.tasks.mono_scene_fm.configuration.experiments import experiments
    from src.tasks.mono_scene_fm.skeleton.store import Skeleton

    cfg = experiments()[name]
    spec = cfg.features[0].model_copy(update=dict(dim=8, grid=(2, 4)))
    cfg = cfg.model_copy(
        update=dict(
            features=(spec,),
            width=16,
            heads=2,
            layers=1,
            steps=2,
            updates=1,
            warmup_updates=0,
            schedule="constant",
        )
    )
    src = example("clip_000", 5, "train")
    camera = torch.tensor(
        np.column_stack([src.table[k] for k in ("K", "R", "t")])
    ).float()
    joints = torch.tensor([380.0, 200.0, 0.8, 1.0]).expand(5, 4, 17, 4)
    points = torch.tensor([355.0, 182.0, 0.9, 1.0]).expand(5, 4)
    return cfg, replace(
        src,
        features=torch.randn(spec.shape(5)).bfloat16(),
        pose=Skeleton(joints, camera),
        ball_2d=points,
    )


@pytest.mark.parametrize(
    "name",
    [
        "e017-vjepa-x0",
        "e017-vjepa-x0-temporal",
        "e018-vjepa-videodrop",
        "e019-vjepa-half",
        "e022-vjepa-contact",
        "e023-vjepa-reread",
        "e024-vjepa-fk",
        "e027-vjepa-ray",
        "e029-vjepa-comb",
        "e030-vjepa-point",
    ],
)
def test_vjepa_variants_one_update_and_full_train_statistics(
    name, tmp_path, monkeypatch
):
    from dataclasses import replace

    from src.tasks.mono_scene_fm.training.runner import order_at

    monkeypatch.chdir(tmp_path)
    feedback_body(tmp_path, monkeypatch)
    cfg, src = _vjepa_example(name)
    # The IDs from the pinned train manifest, in reverse order to catch row slicing.
    ids = (
        0,
        1,
        3,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        14,
        15,
        16,
        17,
        18,
        20,
        21,
        25,
        26,
        30,
        31,
        34,
        35,
        36,
        38,
        39,
        41,
        42,
        44,
        46,
        49,
        50,
        51,
        52,
        55,
        57,
        58,
        59,
        60,
        61,
        65,
        66,
        67,
        68,
    )
    shifted = dict(src.teacher, ball_3d=src.teacher["ball_3d"] + 10)
    examples = [
        replace(
            src,
            row=dict(src.row, clip=f"clip_{clip:03d}", camera=f"cam{cam}"),
            teacher=shifted if clip == 1 else src.teacher,
        )
        for clip in reversed(ids)
        for cam in range(4)
    ]
    val = replace(src, row=dict(src.row, split="val", clip="clip_002"))
    data = Dataset(examples, [val], dict(smoke=False), cfg.features, pinned=True)
    samples = data.update_examples(cfg)
    if name == "e019-vjepa-half":
        assert len(samples) == 88
        assert cfg.train_clips == tuple(f"clip_{i:03d}" for i in ids[::2])
        assert {e.name for e in samples} == {
            f"{c}-cam{i}" for c in cfg.train_clips for i in range(4)
        }
        with pytest.raises(ValueError, match="disjoint"):
            replace(data, val=[samples[0]]).update_examples(cfg)
        with pytest.raises(ValueError, match="alternating"):
            data.update_examples(
                cfg.model_copy(
                    update={"train_clips": tuple(f"clip_{i:03d}" for i in ids[1::2])}
                )
            )
        with pytest.raises(ValueError, match="four views"):
            replace(data, train=examples[:-1]).update_examples(cfg)
    else:
        assert samples is data.train
    store = LocalArtifactStore(tmp_path / name)
    result = train(cfg, data, store, "training", CPU)
    row = result["final"]
    assert row["step"] == 1 and row["name"] == samples[order_at(0, len(samples))].name
    assert np.isfinite(row["grad_norm_before_clip"]) and row["feedback"]
    assert ("temporal" in row["train"]) == bool(cfg.temporal_weight)
    assert ("fk" in row["train"]) == bool(cfg.fk_weight)
    assert ("video_dropped" in row) == bool(cfg.video_dropout)
    _, stats, saved = restore(store.local_root / LAST, cfg, data, "eval", CPU)
    assert saved["config"] == cfg.model_dump()
    reference = statistics(examples)
    torch.testing.assert_close(stats.constant(5), reference.constant(5), rtol=0, atol=0)
    torch.testing.assert_close(stats.std, reference.std, rtol=0, atol=0)
    if cfg.train_clips:
        assert not torch.equal(stats.mean.ball, statistics(samples).mean.ball)


def test_clean_fm_weights_only_the_split_loss_and_reuses_clean_feedback(
    tmp_path, monkeypatch
):
    from src.tasks.mono_scene_fm.models.process import Process
    from src.tasks.mono_scene_fm.training.objective import flow_loss, masked_mse

    monkeypatch.chdir(tmp_path)
    feedback_body(tmp_path, monkeypatch)
    cfg, src = _vjepa_example("e017-vjepa-x0-temporal")
    model = Velocity(cfg).eval()
    stats = statistics([src], temporal=True)
    calls = []
    model.register_forward_hook(lambda _, args, out: calls.append((args, out)))
    monkeypatch.setattr(Process, "time", lambda *_: torch.tensor(0.99))
    losses = flow_loss(model, src, stats, torch.Generator(), feedback=True)
    (_, _, first), pred = calls[0]
    (_, _, second), output = calls[1]
    expected = model.feedback(first, stats.decode(pred))
    torch.testing.assert_close(second.ball_error, expected.ball_error)
    torch.testing.assert_close(second.error, expected.error)
    terms = masked_mse(
        output,
        stats.normalize(src.target()),
        src.weights(),
        pelvis=src.pelvis_weight(),
        loss="split",
        static_weight=cfg.static_weight,
    )
    for key in terms.keys() - {"total"}:
        torch.testing.assert_close(losses[key], terms[key] * 400)
    expected_total = terms["total"] * 400 + 0.5 * (
        losses["projection_ball"] + losses["projection_pelvis"] + losses["temporal"]
    )
    torch.testing.assert_close(losses["total"], expected_total)


def test_video_dropout_no_leak_train_and_diagnostic(tmp_path, monkeypatch):
    from dataclasses import replace

    from src.tasks.mono_scene_fm.evaluation.diagnostics import diagnostics
    from src.tasks.mono_scene_fm.training.objective import flow_loss
    from src.tasks.mono_scene_fm.training.runner import Updater

    monkeypatch.chdir(tmp_path)
    body = feedback_body(tmp_path, monkeypatch)
    cfg, src = _vjepa_example("e018-vjepa-videodrop")
    model = Velocity(cfg)
    stats = statistics([src])
    preds = []
    handle = model.register_forward_hook(lambda _, args, out: preds.append(out))
    # Same FM draw and dropout masks. Both feedback passes must ignore the video.
    for example_input in (
        src,
        replace(src, features=torch.full_like(src.features, float("nan"))),
    ):
        torch.manual_seed(123)
        losses = flow_loss(
            model,
            example_input,
            stats,
            torch.Generator(),
            feedback=True,
            hide_video=True,
        )
        assert torch.isfinite(losses["total"])
    handle.remove()
    assert len(preds) == 4
    torch.testing.assert_close(preds[:2], preds[2:], atol=0, rtol=0)
    losses["total"].backward()
    assert model.empty_video is not None and model.empty_video.grad is not None
    assert model.empty_video.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.visual.parameters())
    # All joints and the ball can be absent simultaneously, with calibration retained.
    assert src.pose is not None and src.ball_2d is not None
    pose = src.pose._replace(joints=torch.zeros_like(src.pose.joints))
    empty = model.condition(None, src.frames, pose, torch.zeros_like(src.ball_2d))
    state = model.feedback(empty, src.target())
    assert state.error is not None and state.ball_error is not None
    assert (
        not state.ball_error.any() and not state.error.view(5, 4, 12, 5)[..., :3].any()
    )
    updater = Updater(model, stats, torch.Generator())
    records = [updater.step(src) for _ in range(6)]
    assert [row["video_dropped"] for row in records] == [False] * 5 + [True]
    assert updater.ema is not None
    full = generate(
        updater.ema, stats, src.features, 5, pose=src.pose, ball_2d=src.ball_2d
    )
    hidden = generate(updater.ema, stats, None, 5, pose=src.pose, ball_2d=src.ball_2d)
    assert not torch.equal(full.ball, hidden.ball)
    report = diagnostics(updater.ema, stats, development_data(src), body, tmp_path)
    assert report["no_video"]["overall"]["views"] == 44
    assert report["wrong_video"]["overall"]["views"] == 44


def test_post2_scores_saved_view_and_keeps_missing_inputs_separate(
    tmp_path, monkeypatch
):
    from unittest.mock import Mock

    from scipy.ndimage import gaussian_filter1d

    from src.tasks.mono_scene_fm.evaluation.postprocess import (
        load_prediction,
        score_view,
    )
    from src.tasks.mono_scene_fm.postprocess import Post2, ankles
    from src.tasks.mono_scene_fm.skeleton.store import Skeleton

    body = feedback_body(tmp_path, monkeypatch)
    monkeypatch.setattr(Body, "load", lambda *args: (body, {}))
    weights = tmp_path / "nets.pt"
    torch.save(
        dict(
            nets=[ankles.network().state_dict() for _ in range(3)],
            mu=torch.zeros(83),
            sd=torch.ones(83),
        ),
        weights,
    )
    monkeypatch.setattr(ankles, "WEIGHTS_SHA", file_sha256(weights))
    post = Post2(tmp_path / "ckpt", weights)
    e = example("clip_002", 5, "val")
    camera = torch.tensor(
        np.column_stack([e.table[k] for k in ("K", "R", "t")])
    ).float()
    pose = Skeleton(torch.zeros(5, 4, 17, 4), camera)
    detector = torch.zeros(5, 4)
    source = Mock(inputs=tmp_path / "inputs")
    source.read.return_value = e.table
    poses, balls = Mock(), Mock()
    poses.read.return_value = pose
    balls.read.return_value = detector
    raw = e.target()
    path, out = tmp_path / "seed0.npz", tmp_path / "after.npz"
    np.savez(path, **raw.arrays())
    teacher = tmp_path / "teacher" / e.row["file"]
    teacher.parent.mkdir()
    np.savez(teacher, **e.teacher)
    record = dict(**e.row, sha256=file_sha256(teacher), valid_players=19, ball_frames=4)
    before, after = score_view(e.row, source, poses, balls, post, path, out, record)
    assert before["metrics"]["pelvis_m"] == 0 < after["metrics"]["pelvis_m"]
    # With no observed joints, Adam adds no displacement. The blend uses the
    # first smoothing pass in place of an unavailable ankle estimate.
    first = gaussian_filter1d(raw.players.numpy(), 2, axis=0)
    expected = gaussian_filter1d(first, 2, axis=0)
    expected[..., :2] = (first[..., :2] + expected[..., :2]) / 2
    actual = load_prediction(out, 5)
    np.testing.assert_array_equal(actual.players.numpy(), expected)
    torch.testing.assert_close(actual.ball, raw.ball)
    torch.testing.assert_close(actual.static, raw.static)
    torch.testing.assert_close(load_prediction(path, 5).players, raw.players)
    with pytest.raises(ValueError, match="camera"):
        post(raw, e.camera(), pose._replace(camera=camera + 1), detector.numpy())


def test_web_mixture_updates_only_from_detections_and_replays(tmp_path, monkeypatch):
    from dataclasses import replace

    from src.tasks.mono_scene_fm.configuration.experiments import experiments
    from src.tasks.mono_scene_fm.configuration.flow import FeatureSpec
    from src.tasks.mono_scene_fm.skeleton.store import Skeleton
    from src.tasks.mono_scene_fm.training.objective import flow_loss
    from src.tasks.mono_scene_fm.training.web_2d import (
        MixedDataset,
        WebExample,
        web_loss,
    )

    monkeypatch.chdir(tmp_path)
    feedback_body(tmp_path, monkeypatch)
    spec = FeatureSpec(
        version="tiny", backbone="tiny", revision=None, kind="video", dim=8, grid=(2, 3)
    )
    cfg = experiments()["e013-vjepa-fm"].model_copy(
        update=dict(
            width=16,
            heads=2,
            layers=2,
            features=(spec,),
            updates=8,
            warmup_updates=1,
            checkpoint_every=4,
        )
    )
    src = example("clip_001", 3, "train")
    camera = torch.tensor(
        np.column_stack([src.table[k] for k in ("K", "R", "t")])
    ).float()
    joints = torch.zeros(3, 4, 17, 4)
    joints[:, :, 5:] = torch.tensor([380.0, 200.0, 0.8, 1])
    pose = Skeleton(joints, camera)
    points = torch.tensor([[352.0, 400.0, 0.9, 1]]).expand(3, -1)
    grid = torch.randn(spec.shape(3)).bfloat16()
    src = replace(src, features=grid, pose=pose, ball_2d=points)
    web = WebExample("web-a", "train", grid, pose, points, (True, False, True, False))
    val = replace(src, row=dict(src.row, clip="clip_val", split="val"))
    data = MixedDataset(
        [src],
        [val],
        dict(smoke=False),
        (spec,),
        web_train=(web,),
        web_manifest_sha256="a" * 64,
        web_features={"features": "web"},
    )
    with pytest.raises(ValueError, match="train"):
        replace(data, web_train=(replace(web, split="val"),))
    stats = statistics([src])
    model = Velocity(cfg)
    with pytest.raises(TypeError, match="3D teacher"):
        flow_loss(model, web, stats, torch.Generator())  # type: ignore[arg-type]
    calls = []
    model.register_forward_pre_hook(lambda _, args: calls.append(args[1].item()))
    web_loss(model, web, stats, torch.Generator())["total"].backward()
    assert calls == [0.0]
    for layer in (model.visual, model.outputs[0], model.outputs[1], model.outputs[5]):
        assert layer.weight.grad.abs().sum() > 0

    run = LocalArtifactStore(tmp_path / "full")
    train(cfg, data, run, "abc", CPU)
    rows = [
        json.loads(line)
        for line in (run.local_root / "logs/version_0/metrics.jsonl")
        .read_text()
        .splitlines()
    ]
    assert sum(row["example_kind"] == "3d" for row in rows) == 6
    weak = [row for row in rows if row["example_kind"] == "web_2d"]
    assert len(weak) == 2
    for row in weak:
        assert row["name"] == "web-a" and not row["feedback"]
        assert set(row["train"]) == {
            "detected_ball",
            "detected_limbs",
            "ball_points",
            "limbs_points",
            "ball_excluded",
            "limbs_excluded",
            "total",
        }
    interrupted = run.local_root / RECOVERY[1]
    with pytest.raises(ValueError, match="provenance"):
        restore(
            interrupted,
            cfg,
            replace(data, web_manifest_sha256="b" * 64),
            "abc",
            CPU,
            final=False,
        )
    resumed = LocalArtifactStore(tmp_path / "resumed")
    train(cfg, data, resumed, "abc", CPU, interrupted)
    a, b = (torch.load(s.local_root / LAST, weights_only=True) for s in (run, resumed))
    for key in ("model", "ema", "optimizer", "scheduler", "rng", "dropout_rng"):
        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)


def _web_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Two train and two val Web clips with their own grids, plus the match grids."""
    from src.tasks.mono_scene_fm.configuration.experiments import experiments
    from src.tasks.mono_scene_fm.web.data import verify_web
    from src.tasks.mono_scene_fm.web.store import FEATURES, WebInputs

    (spec,) = experiments()["e026-vjepa-web"].features
    directory = tmp_path / "web"
    directory.mkdir()
    rows = []
    table = example("clip_000", 6, "train").table
    for i, split in enumerate(("train", "val", "train", "val")):
        valid: np.ndarray = np.zeros((6, 4, 17), bool)
        valid[:, [0, 3]] = True
        hidden: np.ndarray = np.zeros(6, bool)
        hidden[3:5] = split == "val"
        arrays = dict(
            table,
            uv=np.repeat(np.where(valid, np.float32(300 + i), 0)[..., None], 2, -1),
            score=np.where(valid, np.float32(0.5), 0),
            valid=valid,
            ball=np.tile(np.array([[350, 210 + i, 1, 1]], np.float32), (6, 1)),
            player_slots=np.array([True, False, False, True]),
            hidden=hidden,
            half_turn=np.array(False),
            jpeg=np.zeros((6, 2), np.int64),
        )
        path = directory / f"web_{i:03d}-cam0.npz"
        np.savez(path, **arrays)
        rows.append(
            dict(
                clip=f"web_{i:03d}",
                camera="cam0",
                split=split,
                frames=6,
                players=2,
                video_key=str(i),
                file=path.name,
                sha256=file_sha256(path),
                media="shards/unused.bin",
                media_sha256="0" * 64,
            )
        )
    manifest = save_json(
        dict(schema_version=1, version="web-fixed34-v1", examples=rows),
        directory / "manifest.json",
    )
    source = WebInputs(directory, digest=file_sha256(manifest))
    identity = dict(
        version=FEATURES,
        model=spec.backbone,
        revision="test",
        model_files_sha256="a" * 64,
        frozen=dict(trainable=0, training_modules=0),
        kind="video",
        grid=[28, 48],
        dim=1664,
        frame_stride=2,
    )
    root, match = tmp_path / FEATURES, tmp_path / spec.version
    bind_version(root, identity, source.manifest_sha)
    records = []
    for row in source.rows:
        meta = metadata(row, source.read(row), identity, source.manifest_sha)
        grid = torch.randn(meta["shape"], dtype=torch.bfloat16)
        extra = dict(video_tokens=3 * 28 * 48, seconds=1.0)
        extra.update(peak_allocated=0, peak_reserved=0)
        save_example(root, grid, dict(meta, **extra))
        records.append(check_example(root, meta))
    finish(root, identity, records, source.manifest_sha, len(records))
    bind_version(match, dict(identity, version=spec.version))

    def load(cfg, split):
        assert cfg.features[0].version == spec.version
        return verify_web(source, root, match, cfg.features[0], split)

    return load


@pytest.mark.parametrize(
    "names",
    [
        ("e013-vjepa-fm", "e026-vjepa-web"),
        ("e029-vjepa-comb", "e029-vjepa-comb-web", "e029-vjepa-comb-web-43"),
        ("e030-vjepa-point", "e030-vjepa-general", "e030-vjepa-general-43"),
    ],
)
def test_web_group_trains_from_pinned_grids_and_scores_only_hidden_points(
    tmp_path, monkeypatch, names
):
    """Shared match grids, one extra region for all mixtures, resume and Web val."""
    from contextlib import ExitStack
    from dataclasses import replace
    from unittest.mock import Mock

    from safetensors.torch import save_file

    from src.tasks.mono_scene_fm.ball.store import MANIFEST_SHA
    from src.tasks.mono_scene_fm.configuration.experiments import experiments
    from src.tasks.mono_scene_fm.evaluation.web import compare_web, evaluate_web
    from src.tasks.mono_scene_fm.scripts import flow
    from src.tasks.mono_scene_fm.training import placement
    from src.tasks.mono_scene_fm.training.data import VerifiedDataset, VerifiedExample
    from src.tasks.mono_scene_fm.training.features import GridFile, file_identity

    monkeypatch.chdir(tmp_path)
    feedback_body(tmp_path, monkeypatch)
    runtime = _fake_registration(monkeypatch)
    load = _web_version(tmp_path, monkeypatch)
    configs = experiments()
    base, name, *others = names
    (spec,) = configs[name].features
    src = example("clip_035", 4, "train")
    shape = spec.shape(4)
    path = tmp_path / "match.safetensors"
    save_file({"features": torch.randn(shape, dtype=torch.bfloat16)}, path)
    file = GridFile(path, tuple(shape), file_identity(path))
    train_row = VerifiedExample(src.row, src.table, src.teacher, (file,))
    joints = torch.zeros(4, 4, 17, 4)
    joints[:, :, 5:] = torch.tensor([380.0, 200.0, 0.9, 1.0])
    camera = torch.tensor(np.column_stack([src.table[k] for k in ("K", "R", "t")]))
    pose = torch.cat((joints.flatten(), camera.float().flatten()))
    match = VerifiedDataset(
        [train_row],
        [replace(train_row, row=dict(src.row, clip="clip_057", split="val"))],
        dict(smoke=False, skeleton_sha256="s", ball_sha256=MANIFEST_SHA),
        (spec,),
        torch.cat((pose, pose)),
        torch.tensor([350.0, 210.0, 0.8, 1.0]).repeat(8, 1),
    )
    monkeypatch.setattr(flow, "gpu_device", lambda: CPU)
    monkeypatch.setattr(placement, "VideoInputs", Mock())
    monkeypatch.setattr(placement, "verify_dataset", Mock(return_value=match))
    monkeypatch.setattr(placement, "load_web", load)
    budget = Mock(return_value={})
    monkeypatch.setattr(placement, "budget", budget)
    for where, timing, message in (
        ("gpu", False, "pinned or host"),
        ("pinned", True, "not Web ones"),
    ):
        with pytest.raises(ValueError, match=message):
            placement.prepare_group([name], "v1", where, timing=timing)
    small = dict(width=16, heads=2, layers=1, steps=2, updates=8, warmup_updates=1)
    small.update(checkpoint_every=4)
    store = LocalArtifactStore(tmp_path / name)
    with ExitStack() as resources:
        _, group = placement.prepare_group(
            names, "v1", "pinned", timing=False, parallel=2, resources=resources
        )
        assert all(group[n].web_region is group[name].web_region for n in others)
        cells = 28 * 48 * 1664
        budget.assert_called_once_with([2 * cells, 2 * 3 * cells], 2)
        assert group[base].web is None and group[base].region is group[name].region
        assert "web" not in group[base].summary()
        assert group[name].summary()["web"] == dict(
            loaded_train_examples=2, shared_train_bytes=2 * 2 * 3 * cells
        )
        with group[base].worker(CPU) as (plain, _):
            assert "web_2d" not in plain.identity
            with pytest.raises(ValueError, match="Web configuration"):
                plain.bind(configs[name])
        with group[name].worker(CPU) as (data, _):
            with pytest.raises(ValueError, match="Web configuration"):
                data.bind(configs[base])
            cfg = data.bind(configs[name]).model_copy(update=small)
            hides = cfg.detection_dropout > 0
            if hides:  # often enough for clips of 4 and 6 times
                cfg = cfg.model_copy(update=dict(detection_dropout=0.9))
            assert data.pinned
            if cfg.ball_ray:
                closest = cfg.ball_ray_origin == "closest"
                record = "ball_ray_points" if closest else "ball_ray_centres"
                ((found, cameras),) = flow.ray_limits(cfg, data).items()
                assert found == record
                # Match train and val, then both Web clips. The fixture camera is
                # 20 m from the court, so the record must name every example. Its
                # rays still pass near the net centre.
                assert cameras["examples"] == 1 + 1 + 2
                assert len(cameras["clipped"]) == (0 if closest else 4)
            train(cfg, data, store, "abc", CPU)
            resumed = LocalArtifactStore(tmp_path / "resumed")
            train(cfg, data, resumed, "abc", CPU, store.local_root / RECOVERY[1])
    assert runtime.cudaHostRegister.call_count == 2 + 1 + 2
    assert runtime.cudaHostUnregister.call_count == 5
    log = (store.local_root / "logs/version_0/metrics.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in log]
    web = [r["name"] for r in rows if r["example_kind"] == "web_2d"]
    assert len(rows) == 8 and sorted(web) == ["web_000", "web_002"]
    for r in rows:
        mixed = r["example_kind"] == "web_2d"
        assert ("fk" in r["train"]) == (bool(cfg.fk_weight) and not mixed)
        assert ("below_ankles" in r["train"]) == (bool(cfg.floor_weight) and mixed)
        assert ("hidden_times" in r) == hides
    if hides:
        kinds = {r["example_kind"] for r in rows if r["hidden_times"]["ball"]}
        assert kinds == {"3d", "web_2d"}
    a, b = (
        torch.load(s.local_root / LAST, weights_only=True) for s in (store, resumed)
    )
    for key in ("model", "ema", "optimizer", "rng"):
        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
    assert a["dataset"]["web_2d"]["examples"] == ["web_000", "web_002"]
    assert "feature_metadata_sha256" not in a["dataset"]["web_2d"]["features"]

    # The evaluation process binds the same mixture from host files.
    host = load(cfg, "train").mix(match.open())
    model, stats, _ = restore(store.local_root / LAST, cfg, host, "eval", CPU)
    val = load(cfg, "val")
    with pytest.raises(ValueError, match="Web val"):
        evaluate_web(model, stats, load(cfg, "train"), tmp_path)
    # Moving the hidden points changes their errors, never the generated scene.
    moved = []
    for clip in val.clips:
        table = {k: v.copy() for k, v in clip.table.items()}
        table["uv"][3:5, [0, 3]] += 64
        table["ball"][3:5, 0] -= 32
        moved.append(replace(clip, table=table))
    reports = {}
    for label, clips in (("a", val.clips), ("b", moved)):
        (tmp_path / label).mkdir()
        reports[label] = evaluate_web(
            model, stats, replace(val, clips=clips), tmp_path / label
        )
        for clip in clips:
            saved = f"web_predictions/{clip.row['clip']}.npz"
            with (
                np.load(tmp_path / label / saved) as z,
                np.load(tmp_path / "a" / saved) as first,
            ):
                assert all(np.array_equal(z[k], first[k]) for k in first.files)
    records = {k: v for k, v in reports["a"].items() if k.startswith("ball_ray_")}
    assert set(records) == ({record} if cfg.ball_ray else set())
    assert all(v["examples"] == 2 for v in records.values())
    left, right = (reports[k]["scores"] for k in ("a", "b"))
    assert left["visible"] == right["visible"]
    assert left["hidden"]["limbs"]["points"] == 2 * 2 * 2 * 12
    assert left["hidden"]["ball"]["points"] == 4
    assert left["visible"]["near_limbs"]["points"] == 2 * 4 * 12
    pair = compare_web([tmp_path / "a", tmp_path / "b"])["comparisons"]["a minus b"]
    assert set(pair["hidden"]["ball"]["videos"]) == {"video_0", "video_1"}
    assert set(pair["visible"]["limbs"]["videos"].values()) <= {0.0, None}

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
from src.tasks.mono_scene_fm.features.store import bind_version, metadata, save_example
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
    with pytest.raises(ValueError, match="provenance"):
        restore(run.local_root / LAST, cfg, data, "different", CPU)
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


@pytest.mark.parametrize("name", ["e003c", "e003d", "e003e"])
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
        for name, d, kind in (("v1", 2048, "lm"), ("vit", 8, "vit"))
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


def test_development_evaluation_and_fixed_controls(tmp_path: Path) -> None:
    from dataclasses import replace

    from src.tasks.mono_scene_fm.evaluation.compare import compare
    from src.tasks.mono_scene_fm.evaluation.diagnostics import evaluate_development

    src = example("clip_001", 3, "train")

    def split(count, part):
        return [
            replace(
                src,
                row=dict(src.row, split=part, clip=f"clip_{i:03d}", camera=f"cam{j}"),
            )
            for i in range(count)
            for j in range(4)
        ]

    data = Dataset(split(44, "train"), split(11, "val"), dict(smoke=False))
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


def test_patch_probe_scores_each_stream_on_held_out_clips(tmp_path: Path) -> None:
    from dataclasses import replace

    from src.tasks.mono_scene_fm.evaluation.probe import locations, probe, ranks

    base = example("clip_000", 4, "train")
    where = locations(base, 12)
    assert where[1][0, 0] == 7 * 24 + 12
    grids = []
    for dim in (3, 5):
        grid = torch.zeros((2, 336, dim), dtype=torch.bfloat16)
        for j, indices in enumerate(where):
            grid[0, indices[0], j] = 1
        grids.append(grid.view(2, 14, 24, dim))
    sample = replace(base, features=tuple(grids))
    val = replace(sample, row=dict(sample.row, split="val", clip="clip_002"))
    data = Dataset([sample], [val], dict(probe=True, smoke=False))
    for i in range(2):
        result = probe(data, i, CPU)
        assert result["player"]["feature"]["top4"] == 1.0
        assert result["ball"]["feature"]["auc"] == 1.0
    np.testing.assert_allclose(ranks(np.zeros((1, 336)), np.array([[3]])), [[0.5, 0.0]])
    with pytest.raises(ValueError, match="split"):
        train(
            config("production", ema_decay=None, schedule="cosine"),
            data,
            LocalArtifactStore(tmp_path / "bad"),
            "v2",
            CPU,
        )

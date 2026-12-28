"""Updates on match_001, Web and three-camera examples in one run."""

import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from src.tasks.mono_scene_fm.ball.store import MANIFEST_SHA, manifest_sha
from src.tasks.mono_scene_fm.configuration.experiments import experiments
from src.tasks.mono_scene_fm.configuration.flow import FeatureSpec, FlowConfig
from src.tasks.mono_scene_fm.multiview import score
from src.tasks.mono_scene_fm.multiview.data import RECORDINGS, mix_meiji
from src.tasks.mono_scene_fm.scripts import flow
from src.tasks.mono_scene_fm.training import placement
from src.tasks.mono_scene_fm.training.data import (
    Dataset,
    VerifiedDataset,
    VerifiedExample,
    statistics,
)
from src.tasks.mono_scene_fm.training.features import GridFile, file_identity
from src.tasks.mono_scene_fm.training.runner import Updater, restore, train
from src.tasks.mono_scene_fm.training.saving import LAST, RECOVERY
from src.tasks.mono_scene_fm.training.timing import time_pinned_epoch
from src.tasks.mono_scene_fm.training.web_2d import MixedDataset, WebExample
from src.utils.artifact_store import LocalArtifactStore
from src.utils.io import save_json
from tests.integration.tasks.mono_scene_fm.test_fm_lifecycle import (
    CPU,
    _fake_registration,
    example,
    feedback_body,
)

SLOTS = (True, False, False, True)
SPEC = FeatureSpec(
    version="tiny", backbone="tiny", revision=None, kind="video", dim=8, grid=(2, 3)
)
MEIJI = dict(meiji_version="meiji3-fm-v1", meiji_mix=(3, 1))


def verified(tmp_path: Path, row: dict, frames: int, **fields: object):
    """One example with a grid on disk, its packed pose and its ball points."""
    source = example(row["clip"], frames, row["split"])
    path = tmp_path / f"{row['clip']}.safetensors"
    shape = SPEC.shape(frames)
    save_file({"features": torch.randn(shape, dtype=torch.bfloat16)}, path)
    grid = GridFile(path, tuple(shape), file_identity(path))
    joints = torch.zeros(frames, 4, 17, 4)
    joints[:, :, 5:] = torch.tensor([380.0, 200.0, 0.9, 1.0])
    camera = np.column_stack([source.table[k] for k in ("K", "R", "t")])
    pose = torch.cat((joints.flatten(), torch.tensor(camera).float().flatten()))
    item = VerifiedExample(
        source.row | row, source.table, source.teacher, (grid,), **fields
    )
    return item, pose, torch.tensor([350.0, 210.0, 0.8, 1.0]).repeat(frames, 1)


@pytest.fixture
def data(tmp_path: Path) -> tuple[VerifiedDataset, VerifiedDataset]:
    rows = [("clip_001", "train", 5), ("clip_002", "train", 3), ("clip_009", "val", 4)]
    items, poses, balls = zip(
        *(verified(tmp_path, dict(clip=c, split=s), n) for c, s, n in rows), strict=True
    )
    match = VerifiedDataset(
        list(items[:2]),
        list(items[2:]),
        dict(smoke=False, skeleton_sha256="s", ball_sha256=MANIFEST_SHA),
        (SPEC,),
        torch.cat(poses),
        torch.cat(balls),
    )
    items, poses, balls = zip(
        *(
            verified(
                tmp_path,
                dict(clip=clip, recording=clip[:9], split="val"),
                n,
                player_slots=SLOTS,
            )
            for clip, n in (("video_000-clip_001", 6), ("video_001-clip_004", 4))
        ),
        strict=True,
    )
    for item in items:
        # Far from every position of the match, to show up in its statistics.
        item.teacher["ball_3d"] += 500
        for key in (
            "player_weight",
            "player_pelvis_weight",
            "player_smpl_valid",
        ):
            item.teacher[key][:, 1:3] = 0
    identity = dict(
        version="meiji3-fm-v1",
        recordings=dict(RECORDINGS),
        teacher_sha256="t" * 64,
        teacher_status="confirmed",
        ball_method="i935",
    )
    recordings = VerifiedDataset(
        list(items), [], identity, (SPEC,), torch.cat(poses), torch.cat(balls)
    )
    return match, recordings


def small(name: str, **settings: object) -> FlowConfig:
    cfg = experiments()[name].model_dump() | dict(
        width=16, heads=2, layers=1, steps=2, updates=16, warmup_updates=1
    )
    cfg.update(checkpoint_every=8, validate_every=8, features=(SPEC,), **settings)
    result: FlowConfig = FlowConfig.model_validate(cfg)
    return result


def logged(store: LocalArtifactStore) -> list[dict]:
    path = store.local_root / "logs/version_0/metrics.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_three_kinds_of_updates_share_a_run_and_the_match_keeps_its_scale(
    data, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    feedback_body(tmp_path, monkeypatch)
    match, recordings = data
    plain = match.open()
    first = plain.train[0]
    assert first.pose is not None and first.ball_2d is not None
    web = WebExample("web-a", "train", first.features, first.pose, first.ball_2d, SLOTS)

    def with_web(base: Dataset) -> MixedDataset:
        return MixedDataset(
            base.train,
            base.val,
            base.identity,
            base.specs,
            meiji_train=base.meiji_train,
            web_train=(web,),
            web_manifest_sha256="a" * 64,
            web_features={"features": "web"},
        )

    joint = with_web(mix_meiji(plain, recordings))
    # The order of the two mixtures does not matter for the record.
    assert mix_meiji(with_web(plain), recordings).identity == joint.identity
    base = small("e029-vjepa-comb-web")
    cfg = small("e029-vjepa-comb-web", **MEIJI)
    assert joint.bind(cfg) == cfg
    for wrong, settings in ((joint, base), (with_web(plain), cfg)):
        with pytest.raises(ValueError, match="Three-camera configuration"):
            wrong.bind(settings)

    run = LocalArtifactStore(tmp_path / "joint")
    train(cfg, joint, run, "abc", CPU)
    old = LocalArtifactStore(tmp_path / "old")
    train(base, with_web(plain), old, "abc", CPU)
    rows = logged(run)
    kinds = [r["example_kind"] for r in rows]
    # One in four reads a recording. One in four of the others reads the Web.
    assert (kinds.count("meiji_3d"), kinds.count("web_2d")) == (4, 3)
    others = [r["name"] for r in rows if r["example_kind"] != "meiji_3d"]
    assert others == [r["name"] for r in logged(old)][:12]
    names = [r["name"] for r in rows if r["example_kind"] == "meiji_3d"]
    assert set(names[:2]) == {"video_000-clip_001-cam0", "video_001-clip_004-cam0"}
    # The recordings carry a 3D teacher, including the FK loss of this experiment.
    assert all("fk" in r["train"] for r in rows if r["example_kind"] == "meiji_3d")

    saved, before = (
        torch.load(s.local_root / LAST, weights_only=True) for s in (run, old)
    )
    expected = statistics(plain.train, temporal=True)
    for key, moments in (("mean", expected.mean), ("std", expected.std)):
        for found, reference, value in zip(
            saved[key], before[key], moments, strict=True
        ):
            assert torch.equal(found, reference) and torch.equal(found, value)
    record = json.loads((run.local_root / "config.json").read_text())
    assert record["dataset"]["meiji_3d"]["recordings"]["video_002"] == "val"
    assert record["dataset"]["meiji_3d"]["examples"] == sorted(set(names))
    assert record["config"]["meiji_mix"] == [3, 1]

    interrupted = run.local_root / RECOVERY[1]
    other = replace(recordings, identity=recordings.identity | dict(teacher_sha256="u"))
    with pytest.raises(ValueError, match="provenance"):
        changed = with_web(mix_meiji(plain, other))
        restore(interrupted, cfg, changed, "abc", CPU, final=False)
    resumed = LocalArtifactStore(tmp_path / "resumed")
    train(cfg, joint, resumed, "abc", CPU, interrupted)
    again = torch.load(resumed.local_root / LAST, weights_only=True)
    for key in ("model", "ema", "optimizer", "rng", "dropout_rng"):
        torch.testing.assert_close(saved[key], again[key], atol=0, rtol=0)


def test_a_group_shares_the_recordings_once_for_both_detectors(
    data, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    feedback_body(tmp_path, monkeypatch)
    runtime = _fake_registration(monkeypatch)
    match, recordings = data
    names = ("plain", "meiji-i935", "meiji-a1024")
    configs = {
        "plain": small("e013-vjepa-fm"),
        "meiji-i935": small("e013-vjepa-fm", **MEIJI),
        "meiji-a1024": small("e020-vjepa-a1024", **MEIJI),
    }
    version = configs["meiji-a1024"].ball_version
    monkeypatch.setattr(placement, "experiments", lambda: configs)
    monkeypatch.setattr(flow, "gpu_device", lambda: CPU)
    monkeypatch.setattr(placement, "VideoInputs", Mock())
    monkeypatch.setattr(placement, "verify_dataset", Mock(return_value=match))
    monkeypatch.setattr(
        VerifiedDataset,
        "with_ball",
        lambda self, source, version: replace(
            self,
            identity=self.identity
            | dict(ball_sha256=manifest_sha(version), ball_version=version),
        ),
    )

    def load(cfg: FlowConfig, known: VerifiedDataset | None) -> VerifiedDataset:
        assert (known is None) == (cfg.ball_version is None)
        if known is None:
            first: VerifiedDataset = recordings
            return first
        assert known.balls is not None
        identity = known.identity | dict(ball_method="a1024")
        result: VerifiedDataset = replace(
            known, balls=known.balls + 1, identity=identity
        )
        return result

    monkeypatch.setattr(placement, "load_meiji", load)
    budget = Mock(return_value={})
    monkeypatch.setattr(placement, "budget", budget)
    for where, timing, message in (
        ("gpu", False, "pinned or host"),
        ("host", True, "Timing covers"),
    ):
        with pytest.raises(ValueError, match=message):
            placement.prepare_group(["meiji-i935"], "v1", where, timing=timing)
    with ExitStack() as resources:
        _, group = placement.prepare_group(
            names, "v1", "pinned", timing=False, parallel=2, resources=resources
        )
        budget.assert_called_once_with(
            [sum(match.train_sizes()), sum(recordings.train_sizes())], 2
        )
        assert group["plain"].meiji is None and "meiji" not in group["plain"].summary()
        left, right = (group[name] for name in names[1:])
        assert left.meiji_region is right.meiji_region is not None
        assert left.summary()["meiji"] == dict(
            loaded_train_examples=2,
            shared_train_bytes=2 * sum(recordings.train_sizes()),
        )
        seen: dict[str, torch.Tensor] = {}
        for name in names[1:]:
            with group[name].worker(CPU) as (joint, info):
                assert "worker_meiji_register_seconds" in info
                cfg = joint.bind(configs[name])
                assert joint.pinned and cfg.ball_version in (None, version)
                item = joint.meiji_train[1]
                source = recordings.train[1].files[0].open()
                assert torch.equal(item.features, source)
                assert item.ball_2d is not None
                seen[name] = item.ball_2d
                store = LocalArtifactStore(tmp_path / name)
                train(cfg, joint, store, "abc", CPU)
                # Timing adds the share of the recordings to one pass of the match,
                # and draws what training draws: here 3 updates, after 4 later ones.
                with monkeypatch.context() as patch:
                    drawn: list[str] = []
                    step = Updater.step

                    def spy(self, example, step=step, drawn=drawn, **kwargs):
                        drawn.append(example.name)
                        return step(self, example, **kwargs)

                    patch.setattr(Updater, "step", spy)
                    measured = time_pinned_epoch(cfg, joint, CPU, None)
                rows = logged(store)
                assert drawn == [r["name"] for r in rows[3:7] + rows[:3]]
                kinds = [r["example_kind"] for r in rows[:3]]
                assert measured["meiji_updates"] == kinds.count("meiji_3d")
                assert measured["updates"] - measured["excluded_updates"] == 3
        assert torch.equal(seen[names[1]] + 1, seen[names[2]])
    # Parent: match and recordings. Each worker registers both again.
    assert runtime.cudaHostRegister.call_count == 2 + 2 * 2
    assert runtime.cudaHostUnregister.call_count == 2 + 2 * 2
    # The evaluation process reads the same grids from disk.
    host = mix_meiji(match.open(), recordings)
    restore(tmp_path / "meiji-i935" / LAST, configs["meiji-i935"], host, "x", CPU)


@pytest.mark.parametrize("trained", [False, True])
def test_a_trained_model_reports_no_mean_over_both_uses(
    data, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trained: bool
) -> None:
    def fake(model, stats, examples, body, output, *, development):
        rows = [
            dict(clip=clip, camera="cam0", metrics=dict(ball_m=value))
            for clip, value in (("video_000-clip_001", 1.0), ("video_002-clip_001", 9))
        ]
        for name in ("seed0", "constant"):
            save_json(dict(examples=rows), output / f"{name}.json")
        return dict(generation_weights="ema", seed0="mean", constant="mean")

    sides = dict(overall=1, by_camera=2, by_recording=3, by_use=4)
    monkeypatch.setattr(score, "load", lambda cfg, root: ([], {}, {}))
    monkeypatch.setattr(score, "evaluate", fake)
    monkeypatch.setattr(score, "sides_report", lambda *args: dict(sides))
    settings = MEIJI if trained else {}
    model = Mock(cfg=small("e013-vjepa-fm", **settings))
    report = score.evaluate_meiji(model, Mock(), tmp_path, Mock(), tmp_path)
    assert report["trained_on"] == (["video_000", "video_001"] if trained else [])
    assert report["by_use"]["train"]["mean"] == dict(ball_m=1.0)
    assert report["by_use"]["val"]["constant"] == dict(ball_m=9.0)
    assert ("seed0" in report) == ("overall" in report["sides"]) == (not trained)
    assert report["sides"]["by_use"] == 4 and set(report["by_recording"]) == {
        "video_000",
        "video_002",
    }

"""The recovery check of ``time-group`` on real training runs of the small network."""

import json
import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src.tasks.mono_scene_fm.configuration.flow import FlowConfig
from src.tasks.mono_scene_fm.scripts import flow
from src.tasks.mono_scene_fm.training import benchmark, recovery, runner
from src.tasks.mono_scene_fm.training.data import Dataset, Example
from src.tasks.mono_scene_fm.training.recovery import check_recovery
from src.tasks.mono_scene_fm.training.runner import restore, train
from src.tasks.mono_scene_fm.training.saving import RECOVERY
from tests.integration.tasks.mono_scene_fm.test_fm_lifecycle import CPU, feedback_body
from tests.integration.tasks.mono_scene_fm.test_recipe import clip, config

NAMES = [f"clip_{i:03d}-cam0" for i in range(8)]


@pytest.fixture(autouse=True)
def short(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    feedback_body(tmp_path, monkeypatch)
    # The restart falls inside the first round over the eight views.
    for key, value in dict(UPDATES=10, SAVED=5, WARMUP=2).items():
        monkeypatch.setattr(recovery, key, value)


@pytest.fixture
def cfg() -> FlowConfig:
    return config("e033-ms")


@pytest.fixture
def data(cfg: FlowConfig) -> Dataset:
    lengths = (11, 7, 16, 9, 12, 8, 13, 10)
    clips = [clip(f"clip_{i:03d}", n, i) for i, n in enumerate(lengths)]
    val = [clip(f"clip_{i}", n, i, "val") for i, n in ((100, 6), (101, 14))]
    stats = runner.statistics(clips)
    return Dataset(
        clips, val, dict(smoke=False), cfg.features, pinned=True, stats=stats
    )


def test_a_restart_repeats_the_run_and_leaves_no_weights(
    cfg: FlowConfig, data: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept = tmp_path / "kept.ckpt"

    def keep(root: Path) -> None:
        for path in root.rglob(RECOVERY[1].name):
            shutil.copyfile(path, kept)
        shutil.rmtree(root)

    monkeypatch.setattr(recovery, "shutil", Mock(rmtree=keep))
    work = tmp_path / "work"
    work.mkdir()
    report = check_recovery(cfg, data, CPU, work)
    assert not report["failed"], report["failures"]
    assert report["updates"] == 30 and report["saved_after"] == 5
    assert {v["name"] for v in report["views"]} == set(NAMES)
    assert report["views"][0]["name"] == NAMES[2]
    assert report["views"][1]["name"] == NAMES[1]
    assert report["validation_view"] == dict(name="clip_101-cam0", frames=14)
    parts = {"loss", "model", "ema", "optimizer_mean", "optimizer_square"}
    assert report["differences"].keys() == parts
    for values in report["differences"].values():
        assert values["a_b"]["max"] == values["a_c"]["max"] == 0
    assert report["model_change_after_restart"]["rms"] > 0
    json.dumps(report, allow_nan=False)
    assert list(work.iterdir()) == []
    assert "recovery_check" not in data.identity
    # Not even a copied file continues as the run whose settings it borrowed.
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        restore(kept, cfg, data, recovery.COMMIT, CPU, final=False)
    same = cfg.model_copy(update=report["settings"])
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        restore(kept, same, data, recovery.COMMIT, CPU, final=False)


def moments_lost(saved: Any) -> None:
    for state in saved["optimizer"]["state"].values():
        state["exp_avg"].zero_()


def optimizer_restarted(saved: Any) -> None:
    for state in saved["optimizer"]["state"].values():
        state["step"].fill_(0)


def average_lost(saved: Any) -> None:
    saved["ema"] = saved["model"]


def noise_restarted(saved: Any) -> None:
    saved["rng"] = torch.Generator().manual_seed(saved["seed"]).get_state()


def dropout_restarted(saved: Any) -> None:
    saved["dropout_rng"] = torch.Generator().manual_seed(saved["seed"]).get_state()


def one_update_back(saved: Any) -> None:
    saved["step"] -= 1
    lr = saved["config"]["learning_rate"] * runner.lr_factor(
        FlowConfig.model_validate(saved["config"]), saved["step"]
    )
    saved["scheduler"].update(last_epoch=saved["step"])
    saved["scheduler"]["_last_lr"] = [lr] * len(saved["scheduler"]["_last_lr"])
    for group in saved["optimizer"]["param_groups"]:
        group["lr"] = lr


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (moments_lost, "C: model differs, and A and B are equal"),
        (optimizer_restarted, "C: optimizer update numbers differs"),
        (average_lost, "C: ema differs, and A and B are equal"),
        (noise_restarted, "C: noise generator differs"),
        (dropout_restarted, "C: dropout generator differs"),
        (one_update_back, "C: 11 updates, 10 in A"),
    ],
)
def test_a_state_that_is_not_restored_is_found(
    cfg: FlowConfig,
    data: Dataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: Callable[[Any], None],
    message: str,
) -> None:
    def damaged(*args: Any, **options: Any) -> Any:
        model, stats, saved = restore(*args, **options)
        damage(saved)
        return model, stats, saved

    monkeypatch.setattr(runner, "restore", damaged)
    report = check_recovery(cfg, data, CPU, tmp_path)
    assert report["failed"] and message in report["failures"]


def test_another_order_after_the_restart_is_found(
    cfg: FlowConfig, data: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def restarted(*args: Any) -> Any:
        if args[5:] in ((), (None,)):
            return train(*args)
        with monkeypatch.context() as patch:
            index = runner.example_index
            patch.setattr(runner, "example_index", lambda i, *rest: index(i - 5, *rest))
            return train(*args)

    monkeypatch.setattr(recovery, "train", restarted)
    report = check_recovery(cfg, data, CPU, tmp_path)
    assert any(
        f.startswith("C: update 6 differs in") and "'name'" in f
        for f in report["failures"]
    )


class Prepared:
    """Stands in for the shared features, which need CUDA registration."""

    def __init__(self, data: Dataset):
        self.data = data

    @contextmanager
    def worker(self, _: torch.device) -> Iterator[tuple[Dataset, dict[str, str]]]:
        yield self.data, dict(feature_placement="pinned")


@pytest.fixture
def measure(
    cfg: FlowConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[Dataset, bool], Path]:
    inputs, output = tmp_path / "inputs", tmp_path / "workers-1"
    inputs.mkdir()
    output.mkdir()
    monkeypatch.setenv("TENNIS_MEIJI_IA_INPUT_DIR", str(inputs))
    monkeypatch.setattr(flow, "gpu_device", lambda: CPU)
    monkeypatch.setattr(benchmark, "experiments", lambda: {"small": cfg})
    monkeypatch.setattr(benchmark, "sdpa_kernel", lambda _: nullcontext())
    monkeypatch.setattr(Dataset, "bind", lambda self, cfg: cfg)

    def run(data: Dataset, recovery: bool) -> Path:
        worker = (0, "small", output, Mock(), Mock(), Mock(), Prepared(data))
        try:
            benchmark._worker(*worker, recovery)  # type: ignore[arg-type]
        finally:
            assert list(inputs.iterdir()) == []
        return output

    return run


def test_the_worker_times_first_and_then_checks_the_restart(
    data: Dataset, measure: Callable[[Dataset, bool], Path]
) -> None:
    report = json.loads((measure(data, True) / "0.json").read_text())
    assert report["updates"] == 8 + 4 and report["recovery"]["updates"] == 30
    assert not report["recovery"]["failed"]
    assert report["longest_update"].keys() == {"name", "frames", "seconds"}
    assert report["longest_update"]["name"] == NAMES[2]
    assert report["longest_update"]["frames"] == 16
    assert report["memory"]["peak_rss_bytes"] >= report["memory"]["peak_private_bytes"]


def test_a_failed_check_keeps_the_timing_and_stops_the_worker(
    data: Dataset,
    measure: Callable[[Dataset, bool], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broken = dict(failed=True, failures=["C: scheduler differs"], updates=30)
    monkeypatch.setattr(benchmark, "check_recovery", Mock(return_value=broken))
    with pytest.raises(RuntimeError, match="scheduler"):
        measure(data, True)
    output = tmp_path / "workers-1"
    report = json.loads((output / "0.json").read_text())
    assert report["recovery"] == broken and report["predicted_update_seconds"] > 0
    assert "scheduler" in (output / "0-error.txt").read_text()


def poisoned(data: Dataset, name: str) -> Dataset:
    """The teacher of one view is not a number. Reading the files would refuse it."""

    def change(e: Example) -> Example:
        ball = np.full_like(e.teacher["ball_3d"], np.nan)
        return replace(e, teacher=dict(e.teacher, ball_3d=ball))

    train = [change(e) if e.name == name else e for e in data.train]
    return replace(data, train=train)


def test_a_non_finite_update_names_its_example(
    data: Dataset, measure: Callable[[Dataset, bool], Path], tmp_path: Path
) -> None:
    with pytest.raises((FloatingPointError, RuntimeError)):
        measure(poisoned(data, NAMES[6]), False)
    text = (tmp_path / "workers-1/0-error.txt").read_text()
    assert "Non-finite flow loss" in text and NAMES[6] in text
    assert "already" not in text


def test_a_non_finite_gradient_or_weight_names_its_example(
    cfg: FlowConfig, data: Dataset
) -> None:
    def updater() -> runner.Updater:
        assert data.stats is not None
        return runner.Updater(
            runner.network(cfg, CPU), data.stats, torch.Generator().manual_seed(1)
        )

    first, second = data.train[:2]
    exploding = updater()
    weight = next(iter(exploding.model.parameters()))
    weight.register_hook(lambda grad: grad * torch.inf)
    with pytest.raises(RuntimeError, match="non-finite") as error:
        exploding.step(first)
    assert error.value.__notes__ == [f"Update 1: {first.name}"]

    broken = updater()
    broken.step(first)
    with torch.no_grad():
        next(iter(broken.model.parameters())).fill_(torch.nan)
    with pytest.raises(FloatingPointError) as error:
        broken.step(second)
    assert error.value.__notes__ == [
        f"Update 2: {second.name}",
        f"Weights already non-finite after {first.name}",
    ]

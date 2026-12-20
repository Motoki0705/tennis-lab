"""Validation selection and paired CPU evaluation preserve training contracts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

from src.tasks.slcs.evaluation.run_evaluation import (
    evaluate_training_run,
    evaluation_config,
    select_checkpoint,
)
from tests.support.tasks.slcs.evaluation import (
    checkpoints as _checkpoints,
)
from tests.support.tasks.slcs.evaluation import (
    evaluation_fixture_config as _config,
)


def test_selection_ignores_test_scores_mtime_and_stale_best_path(
    tmp_path: Path,
) -> None:
    best = _checkpoints(tmp_path)
    chosen, receipt = select_checkpoint(tmp_path)
    assert chosen == best
    assert receipt["selected"]["epoch_zero_based"] == 2
    assert receipt["selected"]["validation_score"] == 2
    assert "requested_last_checkpoint" not in receipt


def test_multiple_last_requires_explicit_callback_source(tmp_path: Path) -> None:
    best = _checkpoints(tmp_path)
    original = best.parent / "last.ckpt"
    resumed = tmp_path / "logs/version_1/checkpoints/last.ckpt"
    resumed.parent.mkdir(parents=True)
    state = torch.load(original, weights_only=False)
    other = best.parent / "epoch=9.ckpt"
    state["callbacks"]["validation"]["best_k_models"] = {str(other): 0.5}
    torch.save(state, resumed)
    # The explicitly selected resumed source can be older than the original.
    os.utime(resumed, (1, 1))
    with pytest.raises(ValueError, match="--last-checkpoint"):
        select_checkpoint(tmp_path)
    fragment = str(resumed.relative_to(tmp_path))
    chosen, receipt = select_checkpoint(tmp_path, last_checkpoint=fragment)
    assert chosen == other
    assert receipt["last_checkpoint"] == str(resumed)
    assert receipt["requested_last_checkpoint"] == fragment
    assert receipt["selected"]["validation_score"] == 0.5
    chosen, _ = select_checkpoint(tmp_path, last_checkpoint=str(original.relative_to(tmp_path)))
    assert chosen == best


@pytest.mark.parametrize("fragment", [
    "../last.ckpt", "logs/../last.ckpt", "./last.ckpt", "logs//last.ckpt",
    "/tmp/last.ckpt", "C:/last.ckpt", "logs\\last.ckpt", "logs/version_0/checkpoints/epoch=2.ckpt", "",
])
def test_explicit_last_rejects_invalid_fragments(tmp_path: Path, fragment: str) -> None:
    _checkpoints(tmp_path)
    with pytest.raises(ValueError, match="training-run-relative"):
        select_checkpoint(tmp_path, last_checkpoint=fragment)


def test_explicit_last_rejects_missing_directory_and_symlink_escape(tmp_path: Path) -> None:
    run = tmp_path / "run"
    _checkpoints(run)
    with pytest.raises(FileNotFoundError):
        select_checkpoint(run, last_checkpoint="missing/last.ckpt")
    directory = run / "directory/last.ckpt"
    directory.mkdir(parents=True)
    with pytest.raises(ValueError, match="file within"):
        select_checkpoint(run, last_checkpoint="directory/last.ckpt")
    outside = tmp_path / "last.ckpt"
    outside.write_bytes(b"not loaded")
    (run / "last.ckpt").symlink_to(outside)
    with pytest.raises(ValueError, match="file within"):
        select_checkpoint(run, last_checkpoint="last.ckpt")


@pytest.mark.parametrize("failure", ["outside", "nan", "missing", "ambiguous"])
def test_invalid_retained_selection_is_rejected(tmp_path: Path, failure: str) -> None:
    run = tmp_path / "run"
    best = _checkpoints(run)
    last = best.parent / "last.ckpt"
    state = torch.load(last, weights_only=False)
    if failure == "outside":
        outside = tmp_path / "outside.ckpt"
        torch.save({"epoch": 1}, outside)
        state["callbacks"]["validation"]["best_k_models"] = {str(outside): 0.0}
    elif failure == "nan":
        state["callbacks"]["validation"]["best_k_models"] = {str(best): float("nan")}
    elif failure == "missing":
        state["callbacks"]["validation"]["best_k_models"] = {}
    else:
        state["callbacks"]["other"] = state["callbacks"]["validation"]
    torch.save(state, last)
    with pytest.raises(ValueError):
        select_checkpoint(run)


def test_config_keeps_quality_windows_and_tokens_without_mutating_training(
    tmp_path: Path,
) -> None:
    cfg = _config(tmp_path)
    before = OmegaConf.to_container(cfg.data, resolve=True)
    run = tmp_path / "outputs/slcs/train/example/run-001"
    best = _checkpoints(run)
    result = evaluation_config(
        cfg,
        training_run=run,
        checkpoint=best,
        output_root=tmp_path / "outputs",
        output="slcs/evaluate/example/run-001",
        split="val",
        device="cpu",
        batch_size=2,
    )
    expected = OmegaConf.to_container(cfg.data, resolve=True)
    assert isinstance(expected, dict)
    expected["augmentation"]["enabled"] = False
    assert OmegaConf.to_container(result.data, resolve=True) == expected
    assert OmegaConf.to_container(cfg.data, resolve=True) == before


def test_existing_output_rejected_before_checkpoint_or_model_loading(
    tmp_path: Path,
) -> None:
    (tmp_path / "slcs/evaluate/example/run-001").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        evaluate_training_run(
            training_run=Path("does-not-exist"),
            output_root=tmp_path,
            output="slcs/evaluate/example/run-001",
            domain_prefixes=[],
            default_domain="all",
        )


def test_relative_output_root_is_rejected_without_cwd_resolution() -> None:
    with pytest.raises(ValueError, match="explicit absolute path"):
        evaluate_training_run(
            training_run=Path("slcs/train/example/run-001"),
            output_root=Path("relative-output"),
            output="slcs/evaluate/example/run-001",
            domain_prefixes=[],
            default_domain="all",
        )


@pytest.mark.parametrize(
    "output",
    [
        "slcs/evaluate/example/./run-001",
        "slcs/evaluate/./run-001",
        "slcs/evaluate/example/../run-001",
        "slcs/evaluate/../run-001",
        "slcs/evaluate//run-001",
        "slcs/evaluate/example/run-001/",
        "slcs/evaluate/example/run-001//",
        "slcs/evaluate/example\\nested/run-001",
        "/slcs/evaluate/example/run-001",
    ],
)
def test_output_requires_exact_raw_segments(tmp_path: Path, output: str) -> None:
    with pytest.raises(ValueError, match="output must be slcs/evaluate"):
        evaluate_training_run(
            training_run=Path("does-not-exist"),
            output_root=tmp_path,
            output=output,
            domain_prefixes=[],
            default_domain="all",
        )


def test_cuda_requires_queue_before_any_model_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TENNIS_RUN_ID", raising=False)
    monkeypatch.delenv("TENNIS_REPRO_DIR", raising=False)
    with pytest.raises(ValueError, match="training queue"):
        evaluate_training_run(
            training_run=Path("missing"),
            output_root=tmp_path,
            output="slcs/evaluate/example/run-001",
            device="cuda:0",
            domain_prefixes=[],
            default_domain="all",
        )


@pytest.mark.parametrize(
    "requested", [[], ["--splits", "val", "test", "--ball-train-mean", "--gap-no-rgb", "--last-checkpoint", "logs/version_1/checkpoints/last.ckpt"]]
)
def test_cli_test_evaluation_is_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requested: list[str]
) -> None:
    from src.tasks.slcs.scripts import evaluate_run

    calls = []

    def evaluate(**kwargs: Any) -> Path:
        calls.append(kwargs)
        return tmp_path

    monkeypatch.setattr(evaluate_run, "evaluate_training_run", evaluate)
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate_slcs_run",
            "--output-root",
            str(tmp_path),
            "--training-run",
            "slcs/train/example/run-001",
            "--output",
            "slcs/evaluate/example/run-001",
            "--domain-prefix",
            "video_=meiji",
            "--default-domain",
            "broadcast",
            *requested,
        ],
    )
    evaluate_run.main()
    assert calls[0]["splits"] == (["val", "test"] if requested else ["val"])
    assert calls[0]["domain_prefixes"] == [("video_", "meiji")]
    assert calls[0]["ball_train_mean"] == bool(requested)
    assert calls[0]["gap_no_rgb"] == bool(requested)
    assert calls[0]["last_checkpoint"] == ("logs/version_1/checkpoints/last.ckpt" if requested else None)

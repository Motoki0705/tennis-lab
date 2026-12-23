"""Records and refusals around fine-tuning on another dataset."""

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from src.tasks.ball_detection.scripts import adapt_to_match as cli
from src.tasks.ball_detection.training.temporal.adaptation import describe_adaptation
from src.tasks.ball_detection.training.temporal.throughput import summarize_updates


def _data(name: str, **splits: str) -> dict[str, Any]:
    return dict(snapshot=dict(digests={name: name}), splits=splits, split_sha256=name, summaries={})


def test_the_origin_keeps_its_own_snapshot_format_and_decoder_version() -> None:
    origin = dict(
        data=dict(_data("old", a="train", b="train", c="val"), snapshot=dict(directory="/content/old")),
        image_decode=dict(decoder="nvjpeg", version="0.29.1"),
    )
    current = _data("new", d="train", e="val") | dict(teacher_frames=dict(frames=7))
    record = describe_adaptation(origin, current, dict(decoder="nvjpeg", version="0.28.0"))
    assert record["origin"] == dict(
        data=dict(snapshot=dict(directory="/content/old"), clips_by_split=dict(train=2, val=1),
                  split_sha256="old", teacher_frames=None),
        image_decode=dict(decoder="nvjpeg", version="0.29.1"),
    )
    assert record["current"]["data"]["teacher_frames"] == dict(frames=7)
    assert record["current"]["image_decode"]["version"] == "0.28.0"


def test_test_clips_and_unchanged_data_are_refused() -> None:
    data, decoder = _data("same", a="train", b="val"), dict(version="1")
    with pytest.raises(ValueError, match="test clips"):
        describe_adaptation(dict(data=data, image_decode=decoder), _data("new", a="train", b="test"), decoder)
    with pytest.raises(ValueError, match="without adaptation"):
        describe_adaptation(dict(data=data, image_decode=decoder), data, decoder)
    assert describe_adaptation(dict(data=data, image_decode=decoder), data, dict(version="2"))


def _run(directory: Path, seconds: list[float]) -> Path:
    (directory / "run.json").write_text(json.dumps(dict(recipe=dict(budget=dict(updates=100)))))
    rows = [
        dict(update=i, seconds=value, data_wait_seconds=value / 4, loss=float(10 - i),
             peak_vram_bytes=100 + i, peak_reserved_vram_bytes=200 - i)
        for i, value in enumerate(seconds, 1)
    ]
    (directory / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    # A validation report beside the log must not reach the trial summary.
    (directory / "validation-update-00000006.json").write_text('{"metrics": {"mean_error_px": 3}}')
    return directory


def test_trial_summary_leaves_compilation_out_of_the_rates(tmp_path: Path) -> None:
    summary = summarize_updates(_run(tmp_path, [40.0, 2.0, 2.0, 2.0, 6.0, 2.0]), warmup=1)
    assert summary == dict(
        updates=6, excluded_updates=1, excluded_seconds=40.0, median_seconds_per_update=2.0,
        mean_seconds_per_update=pytest.approx(2.8), data_wait_fraction=pytest.approx(0.25),
        peak_vram_bytes=106, peak_reserved_vram_bytes=199, train_loss_first_third=8.5,
        train_loss_last_third=4.5, budget_updates=100, projected_seconds=pytest.approx(40 + 99 * 2.8),
    )
    with pytest.raises(ValueError, match="more than 6"):
        summarize_updates(tmp_path, warmup=6)


@pytest.mark.parametrize("command,target,inputs,options", [
    ("prepare", "prepare_match_windows", ("dataset", "timeline"), ["--window-length", "64"]),
    ("export-scene", "export_scene_checkpoint", ("run",), []),
])
def test_cli_hands_over_checked_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    command: str, target: str, inputs: tuple[str, ...], options: list[str],
) -> None:
    called: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def capture(*args: Any, **kwargs: Any) -> dict[str, bool]:
        called.append((args, kwargs))
        return dict(done=True)

    monkeypatch.setattr(cli, target, capture)
    paths = {name: tmp_path / name / "input" for name in inputs} | dict(output=tmp_path / "new/output")
    argv = [command, *(part for name, path in paths.items() for part in (f"--{name}", str(path))), *options]
    monkeypatch.setattr(sys, "argv", ["adapt", *argv])
    with pytest.raises(ValueError):  # Missing inputs stop before the work starts.
        cli.main()
    assert not called
    for name in inputs:
        paths[name].mkdir(parents=True)
    cli.main()
    assert called[0][0] == tuple(paths.values()) and json.loads(capsys.readouterr().out) == dict(done=True)
    assert [config.window_length for config in called[0][1].values()] == ([64] if options else [])

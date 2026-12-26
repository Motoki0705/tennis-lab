"""Test the acceptance rule of E005 on small score files."""

from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

RUN = Path(__file__).parents[3] / "knowledge/runs/run-court-weak-views"
Files = dict[str, dict[str, Any]]


@pytest.fixture
def rule(monkeypatch: pytest.MonkeyPatch) -> Any:
    names = ("adopt_reconstruction", "adopt", "compare", "report", "train")
    monkeypatch.syspath_prepend(str(RUN))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module("adopt_reconstruction")
    yield module
    for name in names:
        sys.modules.pop(name, None)


def scored(model: str, sha256: str, found: int, broadcast: float) -> Files:
    """One model that places the court correctly in the first ``found`` of 96 images."""
    rows = [
        {"clip": f"c{i // 4:02}", "camera": f"cam{i % 4}",
         "h_ok": i < found, "h_px": 2.0 if i < found else None}
        for i in range(96)
    ]  # fmt: skip
    images = [{"id": str(i), "kp": [broadcast, None]} for i in range(3)]
    return {
        f"e005-{model}.json": {
            "checkpoint_sha256": sha256, "limit": None,
            "queue_run_id": f"raw-{model}", "sets": {"tcd-val": images},
        },
        f"e005-pipeline-{model}.json": {
            "checkpoint_sha256": sha256, "queue_run_id": f"pipeline-{model}", "rows": rows,
        },
        f"repro/raw-{model}/run.json": {"commit": "a", "patch_bytes": 0},
        f"repro/pipeline-{model}/run.json": {"commit": "a", "patch_bytes": 0},
    }  # fmt: skip


@pytest.fixture
def files(rule: Any) -> Files:
    result = scored("b863", rule.BASES["deployed"].sha256, 50, 1.0)
    for seed in (42, 43):
        result |= scored(f"s{seed}", f"sha-{seed}", 60, 1.2)
        result[f"runs/e005-far-s{seed}.json"] = {
            "base": "deployed", "seed": seed, "updates": 3000,
            "subset": f"far-4000-s{seed}", "checkpoint_sha256": f"sha-{seed}",
        }  # fmt: skip
    return result


@pytest.fixture
def judge(rule: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    def run(files: Files) -> int:
        for name, content in files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(content))
        root = str(tmp_path)
        monkeypatch.setattr(
            sys, "argv", ["rule", "--scores", root, "--campaign", root, "--queue", root]
        )
        return int(rule.main())

    return run


def test_accepts_when_both_seeds_place_more_courts(
    judge: Callable[[Files], int], files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    assert judge(files) == 0
    output = capsys.readouterr().out
    assert "b863: correct 50/96 (cam0=13 cam1=13 cam2=12 cam3=12), wrong 0" in output
    assert "s43: +10 images" in output and "gained 10, lost 0" in output


def no_gain(files: Files) -> None:
    for row in files["e005-pipeline-s43.json"]["rows"][50:60]:
        row.update(h_ok=False, h_px=None)


def wrong_court(files: Files) -> None:
    files["e005-pipeline-s43.json"]["rows"][95]["h_px"] = 80.0


def worse_broadcast(files: Files) -> None:
    for row in files["e005-s43.json"]["sets"]["tcd-val"]:
        row["kp"][0] = 1.31


@pytest.mark.parametrize("change", [no_gain, wrong_court, worse_broadcast])
def test_one_failing_seed_is_not_accepted(
    judge: Callable[[Files], int], files: Files, change: Callable[[Files], None]
) -> None:
    change(files)
    assert judge(files) == 3


@pytest.mark.parametrize(
    ("name", "values", "message"),
    [
        ("runs/e005-far-s43.json", {"seed": 42}, "not trained as agreed"),
        ("runs/e005-far-s43.json", {"base": "scene-4"}, "not trained as agreed"),
        ("e005-b863.json", {"checkpoint_sha256": "sha-42"}, "other weights"),
        ("e005-pipeline-s42.json", {"checkpoint_sha256": "sha-43"}, "other weights"),
        ("e005-s42.json", {"limit": 600}, "not all broadcast"),
        ("repro/raw-b863/run.json", {"commit": "b"}, "Other scoring code"),
        ("repro/pipeline-s42/run.json", {"patch_bytes": 9}, "changed files"),
    ],
)
def test_files_outside_the_fixed_conditions_are_refused(
    judge: Callable[[Files], int], files: Files,
    name: str, values: dict[str, Any], message: str,
) -> None:  # fmt: skip
    files[name].update(values)
    with pytest.raises(ValueError, match=message):
        judge(files)


@pytest.mark.parametrize("models", [("s42",), ("b863", "s42", "s43")])
def test_every_model_needs_the_same_96_images(
    judge: Callable[[Files], int], files: Files, models: tuple[str, ...]
) -> None:
    for model in models:
        del files[f"e005-pipeline-{model}.json"]["rows"][48:]
    with pytest.raises(ValueError, match="Other Meiji images|24 clips"):
        judge(files)


def test_every_model_needs_the_same_broadcast_points(
    judge: Callable[[Files], int], files: Files
) -> None:
    files["e005-s42.json"]["sets"]["tcd-val"][0]["kp"][1] = 1.0
    with pytest.raises(ValueError, match="Other broadcast"):
        judge(files)

"""What the check before a training says about a checkpoint beside the updates."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from src.tasks.mono_scene_fm.training import saving
from src.tasks.mono_scene_fm.training.saving import LAST, LOG
from src.tasks.mono_scene_fm.training.snapshot import BEHIND, Watched, failures
from src.utils.artifact_store import LocalArtifactStore

NAMES = "a", "b"


class Runs:
    """Two of them, whose updates change the weights and one of two moments in place."""

    def __init__(self, root: Path) -> None:
        self.store, self.done = LocalArtifactStore(root), 0
        self.roots = [root / name for name in NAMES]
        for own in self.roots:
            (own / LAST.parent).mkdir(parents=True)
            (own / LOG).write_text("")
        self.weights = [torch.arange(4.0), torch.arange(4.0) + 9]
        self.moments = [dict(m=w * 2, unused=w * 3) for w in self.weights]
        self.found: list[dict[str, Any]] = []
        self.saver = Watched(self.store, self.roots, 5, None, found=self.found)

    def update(self) -> None:
        self.done += 1
        for w, m in zip(self.weights, self.moments, strict=True):
            w += 1
            m["m"] *= 0.5
        self.saver.news()

    def save(self, *, last: bool = False) -> None:
        states = [
            dict(
                config=dict(name=name),
                step=self.done,
                model=dict(w=w),
                optimizer=dict(state={0: m}, groups=[dict(lr=0.1, betas=(0.9, 0.99))]),
                rng=torch.tensor([self.done], dtype=torch.uint8),
                nothing=[],
            )
            for name, w, m in zip(NAMES, self.weights, self.moments, strict=True)
        ]
        self.saver.save(states, last=last)

    def go(self, *moves: str) -> list[dict[str, Any]]:
        with self.saver:
            for move in moves:
                getattr(self, move)()
        return self.found


def test_a_checkpoint_is_compared_after_the_next_updates(tmp_path: Path) -> None:
    runs = Runs(tmp_path)
    more = ["update"] * (BEHIND + 1)
    found = runs.go("update", "save", *more, "save", *more)
    assert [row["update"] for row in found] == [1, BEHIND + 2]
    for row in found:
        assert row["updates_before_the_write"] >= BEHIND
        assert row["runs"] == list(NAMES) and row["different"] == []
        # Of each: name, step, w, m, unused, lr, two betas, rng and an empty list.
        assert (row["items"], row["tensors"]) == (2 * 10, 2 * 4)
        assert row["tensors_changed_by_them"] == 2 * 2
    assert failures(found, 2) == []
    assert failures(found, 3) == ["2 checkpoints were compared, and not 3"]


def test_without_an_update_nothing_was_tested(tmp_path: Path) -> None:
    (row,) = runs = Runs(tmp_path).go("update", "save")
    assert (row["updates_before_the_write"], row["different"]) == (0, [])
    assert failures(runs, 1) == [
        "the checkpoint after update 1 was not tested: no update changed anything"
    ]
    # Nor by updates that leave everything as it is.
    idle = dict(row, updates_before_the_write=5, tensors_changed_by_them=0)
    assert "was not tested" in failures([idle], 1)[0]


def alias(states: Any) -> Any:
    return states


def only_the_first_run(states: Any) -> Any:
    return [copied(states[0]), *states[1:]]


def another_type(states: Any) -> Any:
    first, *others = copied(states)
    return [first | dict(model=dict(w=first["model"]["w"].double())), *others]


def one_is_missing(states: Any) -> Any:
    first, *others = copied(states)
    return [{k: v for k, v in first.items() if k != "nothing"}, *others]


copied = saving.copied


@pytest.mark.parametrize(
    ("wrong", "different"),
    [
        (
            alias,
            [f"{n}: {x}" for n in NAMES for x in ("model.w", "optimizer.state.0.m")],
        ),
        (only_the_first_run, ["b: model.w", "b: optimizer.state.0.m"]),
        (another_type, ["a: model.w"]),
        (one_is_missing, ["a: nothing"]),
    ],
)
def test_every_item_that_differs_is_named(
    wrong: Callable[[Any], Any],
    different: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def once(states: Any) -> Any:
        monkeypatch.setattr(saving, "copied", copied)  # it calls itself
        return wrong(states)

    monkeypatch.setattr(saving, "copied", once)
    found = Runs(tmp_path).go("update", "save", *["update"] * BEHIND)
    assert found[0]["different"] == different
    (reason,) = failures(found, 1)
    assert f"{len(different)} of 20 items differ ({different[0]}" in reason
    assert reason.endswith(", ...)") == (len(different) > 3)


def test_a_copy_that_arrives_late_is_found_although_the_file_is_right(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As one from a GPU that nobody has waited for. The run writes it at once."""
    kept: list[Any] = []
    write = saving.Saver._write

    def empty(states: Any) -> Any:
        monkeypatch.setattr(saving, "copied", copied)
        kept.append(copied(states))
        result = copied(states)
        result[0]["model"]["w"].zero_()
        return result

    def arrived(self: Any, states: Any, *, last: bool) -> list[Path]:
        states[0]["model"]["w"].copy_(kept[0][0]["model"]["w"])
        files: list[Path] = write(self, states, last=last)
        return files

    monkeypatch.setattr(saving, "copied", empty)
    monkeypatch.setattr(saving.Saver, "_write", arrived)
    runs = Runs(tmp_path)
    (row,) = runs.go("update", "save", *["update"] * BEHIND)
    (file,) = (tmp_path / "a").rglob("*.ckpt")
    right = torch.load(file, weights_only=True)["model"]["w"]
    assert torch.equal(right, torch.arange(4.0) + 1)
    assert row["different"] == ["a: model.w"]


def test_the_last_checkpoint_is_written_as_ever(tmp_path: Path) -> None:
    runs = Runs(tmp_path)
    with runs.saver:
        runs.update()
        runs.save(last=True)
        assert (runs.roots[1] / LAST).exists() and runs.found == []

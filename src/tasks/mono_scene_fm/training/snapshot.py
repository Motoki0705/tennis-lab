"""Does a checkpoint hold the state after its own update, if the updates go on meanwhile?

For the check before a training, on the GPU of the run. ``Watched`` takes the place of the
``Saver`` there. It takes the state by itself while nothing runs, and lets the ``Saver``
do its work. What that would write must be the same at once, bit for bit: a copy may not
have arrived yet. But the file is written only after some more updates, which change the
tensors of the run in place. So everything in it must still be what was there before them.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ..features.inputs import Row
from .saving import LAST, Saver

BEHIND = 3  # updates between the state and the first byte of its file
WAIT_SECONDS = 1800.0  # for them
NAMED = 3  # of the items that differ, in a reason. The report has all of them


def leaves(value: Any, name: str = "") -> Iterator[tuple[str, Any]]:
    """Every value of a checkpoint by its path. An empty container is a value, too."""
    if isinstance(value, dict | list | tuple) and value:
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, item in items:
            yield from leaves(item, f"{name}.{key}" if name else str(key))
    else:
        yield name, value


def bits(value: Any) -> tuple[object, ...]:
    """Equal for the same type and the same bits only. Of a tensor it keeps a digest: the
    state of a run is large. Not by the way of ``saving.copied``."""
    if not isinstance(value, Tensor):
        return type(value), value
    flat = value.detach().clone().cpu().reshape(-1).view(torch.uint8)
    digest = hashlib.sha256(flat.numpy()).hexdigest()
    return value.dtype, tuple(value.shape), digest


def rest() -> None:
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()


class Watch:
    """One checkpoint on its way."""

    def __init__(self, states: Sequence[Row]) -> None:
        rest()
        self.update = states[0]["step"]
        self.runs = [state["config"]["name"] for state in states]
        self.live = self._items(states)  # they change with the updates
        self.kept = {name: bits(value) for name, value in self.live.items()}
        self.tensors = sum(isinstance(value, Tensor) for value in self.live.values())
        rest()
        self.updates = 0  # made since then
        self.changed = 0  # tensors, by these updates
        self.go = threading.Event()

    @staticmethod
    def _items(states: Sequence[Row]) -> dict[str, Any]:
        """The names tell apart the runs that train side by side."""
        of_runs = {state["config"]["name"]: state for state in states}
        if len(of_runs) != len(states):
            raise ValueError("Expected runs with different names")
        return {
            f"{run}: {name}": value
            for run, state in of_runs.items()
            for name, value in leaves(state)
        }

    def let_go(self) -> None:
        """Between two updates. Without a changed tensor the file would prove nothing."""
        if not self.go.is_set():
            self.changed = sum(
                bits(value) != self.kept[name]
                for name, value in self.live.items()
                if isinstance(value, Tensor)
            )
            self.live = {}
            self.go.set()

    def differing(self, states: Sequence[Row]) -> set[str]:
        found = {name: bits(value) for name, value in self._items(states).items()}
        names = self.kept | found
        return {name for name in names if self.kept.get(name) != found.get(name)}

    def compared(self, updates: int, early: set[str], files: Sequence[Path]) -> Row:
        """``early`` are those that differed before the updates."""
        states = [
            torch.load(file, map_location="cpu", weights_only=True, mmap=True)
            for file in files
        ]
        different = early | self.differing(states)
        unknown = sorted(different - self.kept.keys())
        return dict(
            runs=self.runs,
            update=self.update,
            updates_before_the_write=updates,
            tensors_changed_by_them=self.changed,
            items=len(self.kept),
            tensors=self.tensors,
            different=[*(n for n in self.kept if n in different), *unknown],
        )


class Watched(Saver):
    """Adds what it finds about every checkpoint but the last one to ``found``."""

    def __init__(self, *arguments: Any, found: list[Row]) -> None:
        super().__init__(*arguments)
        self.found = found
        self._watch: Watch | None = None

    def _let_go(self) -> None:
        if self._watch is not None:
            self._watch.let_go()

    def __exit__(self, *error: object) -> None:
        self._let_go()
        super().__exit__(*error)

    def news(self) -> Row:
        """The run asks for them once after every update."""
        if self._watch is not None:
            self._watch.updates += 1
            if self._watch.updates >= BEHIND:
                self._let_go()
        return super().news()

    def save(self, states: Sequence[Row], *, last: bool) -> None:
        self._let_go()
        if self._work is not None:
            self._work[0].join()  # it still has the watch over the one before this one
        self._watch = None if last else Watch(states)
        super().save(states, last=last)

    def _write(self, states: Sequence[Row], *, last: bool) -> list[Path]:
        watch = self._watch
        files: list[Path]
        if watch is None:
            files = super()._write(states, last=last)
            return files
        early = watch.differing(states)
        if not watch.go.wait(WAIT_SECONDS):
            raise TimeoutError(f"No {BEHIND} updates in {WAIT_SECONDS:g} s")
        updates = watch.updates
        files = super()._write(states, last=last)
        checkpoints = [file for file in files if file.suffix == LAST.suffix]
        self.found.append(watch.compared(updates, early, checkpoints))
        return files


def failures(found: Sequence[Row], expected: int) -> list[str]:
    """Why the checkpoints of a run cannot be trusted, or were not tested."""
    reasons = []
    if len(found) != expected:
        reasons.append(f"{len(found)} checkpoints were compared, and not {expected}")
    for row in found:
        about = f"the checkpoint after update {row['update']}"
        if not row["updates_before_the_write"] or not row["tensors_changed_by_them"]:
            reasons.append(f"{about} was not tested: no update changed anything")
        if different := row["different"]:
            some = ", ".join(different[:NAMED])
            more = ", ..." if len(different) > NAMED else ""
            reasons.append(
                f"{about} does not hold the state then: {len(different)} of "
                f"{row['items']} items differ ({some}{more})"
            )
    return reasons

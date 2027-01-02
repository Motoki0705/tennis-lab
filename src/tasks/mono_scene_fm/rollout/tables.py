"""What teaches E038 beside the labels of a view: its contacts and the states of its feet."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import NamedTuple

from torch import nn

from ..features.inputs import Row
from ..models.feedback import LimbFK
from ..selfcorrect.contacts import EventTable
from ..selfcorrect.contacts import Known as Contacts
from ..training.data import Example
from .config import Config
from .feet import Soles
from .foot_teacher import STATES, Feet, FootTable


class Known(NamedTuple):
    contacts: Contacts
    feet: Feet


class Files:
    """Both tables, for every view."""

    def __init__(self, contacts: EventTable, feet: FootTable):
        self.contacts, self.feet = contacts, feet

    def require(self, rows: Sequence[Row]) -> None:
        self.contacts.require(rows)
        self.feet.require(rows)

    def of(self, example: Example) -> Known:
        return Known(self.contacts.of(example), self.feet.of(example))


class Tables(Files):
    """And the soles ``scene -> [F,P,2,K,3]`` that the feet are about."""

    def __init__(self, files: Files, soles: nn.Module):
        super().__init__(files.contacts, files.feet)
        self.soles = soles


def open_files(cfg: Config, contacts: Path, feet: Path, inputs_sha256: str) -> Files:
    """Of the versions that the settings name."""
    return Files(
        EventTable(contacts, cfg.contacts_sha256, inputs_sha256),
        FootTable(feet, cfg.feet.table_sha256, inputs_sha256),
    )


def with_soles(files: Files, checkpoints: Path, fk: LimbFK) -> Tables:
    """``fk`` is on the device of the run."""
    return Tables(files, Soles(checkpoints, fk).to(next(fk.buffers()).device))


def states_of(files: Files, views: Iterable[Example]) -> dict[str, float]:
    """How many feet of all frames of the views are in every state."""
    states = [files.feet.of(view).states for view in views]
    return {
        f"foot_{name}": float(sum((seen == i).sum() for seen in states))
        for i, name in enumerate(STATES)
    }

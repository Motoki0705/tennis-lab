"""What teaches E038 beside the labels of a view: its contacts and the states of its feet."""

from __future__ import annotations

from collections.abc import Sequence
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
from .foot_teacher import Feet, FootTable


class Known(NamedTuple):
    contacts: Contacts
    feet: Feet


class Tables:
    """For every view, and the soles ``scene -> [F,P,2,K,3]`` that the feet are about."""

    def __init__(self, contacts: EventTable, feet: FootTable, soles: nn.Module):
        self.contacts, self.feet, self.soles = contacts, feet, soles

    def require(self, rows: Sequence[Row]) -> None:
        self.contacts.require(rows)
        self.feet.require(rows)

    def of(self, example: Example) -> Known:
        return Known(self.contacts.of(example), self.feet.of(example))


def open_tables(
    cfg: Config,
    contacts: Path,
    feet: Path,
    inputs_sha256: str,
    checkpoints: Path,
    fk: LimbFK,
) -> Tables:
    """Of the versions that the settings name. ``fk`` is on the device of the run."""
    return Tables(
        EventTable(contacts, cfg.contacts_sha256, inputs_sha256),
        FootTable(feet, cfg.feet.table_sha256, inputs_sha256),
        Soles(checkpoints, fk).to(next(fk.buffers()).device),
    )

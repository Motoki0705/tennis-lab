"""Explicit target-court assignment record for canonical datasets."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CourtAssignment:
    """One scene's explicit target court and split."""

    scene_id: str
    split: str
    court_instance_id: str
    candidate_id: str
    selection_seed: int


__all__ = ["CourtAssignment"]

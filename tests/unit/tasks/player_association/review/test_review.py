"""Observable data-flow, missing-state, integrity and read-only regressions."""

from __future__ import annotations

import numpy as np

from src.tasks.player_association.review.reader import identity_spans
from src.tasks.player_association.scripts.review_dataset import PATH_BOUNDARY
from src.utils.configuration import PathDirection
from src.utils.configuration.inventory import EXPECTED_RUNTIME_BOUNDARIES


def test_cli_paths_are_registered_inputs_only() -> None:
    assert all(field.direction is PathDirection.INPUT for field in PATH_BOUNDARY.fields)
    assert (
        next(
            b
            for b in EXPECTED_RUNTIME_BOUNDARIES
            if b.module == "src.tasks.player_association.scripts.review_dataset"
        ).validator_key
        == PATH_BOUNDARY.name
    )


def test_spans_preserve_gaps_even_if_same_anonymous_id() -> None:
    spans = identity_spans(np.array([0, 0, 0, 0]), np.array([True, False, False, True]))
    assert spans == [
        {"start": 0, "end": 1, "person_index": 0},
        {"start": 3, "end": 4, "person_index": 0},
    ]

"""Review decisions must never turn an unobserved ball into position supervision."""

import pytest
from pydantic import ValidationError

from src.tasks.ball_detection.annotation.review.contracts import BallObservation


def test_unresolved_position_cannot_become_a_teacher() -> None:
    with pytest.raises(ValidationError, match="cannot carry a position"):
        BallObservation(track_id="ball", state="unresolved", center=(1.0, 2.0), origin="manual")


def test_model_confirmation_cannot_establish_absence() -> None:
    with pytest.raises(ValidationError, match="do not predict absence"):
        BallObservation(track_id="ball", state="out_of_frame", center=None, origin="model_confirmed")

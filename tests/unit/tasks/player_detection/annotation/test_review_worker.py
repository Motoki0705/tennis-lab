"""A reviewed frame needs distinct image evidence, even when no player was found."""

import pytest
from pydantic import ValidationError

from src.tasks.player_detection.annotation.review.contracts import FrameDecision


@pytest.mark.parametrize(
    ("evidence", "reason"),
    [((), "requires image references"), (("a" * 64, "a" * 64), "must be unique")],
)
def test_review_cannot_claim_missing_or_duplicate_images(
    evidence: tuple[str, ...], reason: str
) -> None:
    with pytest.raises(ValidationError, match=reason):
        FrameDecision(
            reviewed=True, coverage="complete", observations=(), evidence=evidence, notes=()
        )

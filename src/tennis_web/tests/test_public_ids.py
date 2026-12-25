from __future__ import annotations

from typing import Literal

import pytest

from src.tennis_web.backend.public_ids import stored_id

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("kind", ["m", "p", "s"])
def test_public_ids_read_back_to_what_a_bigint_can_hold(kind: Literal["m", "p", "s"]) -> None:
    assert stored_id(kind, f"{kind}-12") == 12
    assert stored_id(kind, f"{kind}-{2**63 - 1}") == 2**63 - 1
    other = "p" if kind == "m" else "m"
    for unknown in (
        "", f"{kind}-", f"{kind}-0", f"{kind}-012", f"{kind}--1", f"{kind}-1x", f"{kind}-12\n", f"{other}-12", "demo-001",
        # Past the bigint range, and past the digits int() accepts.
        f"{kind}-{2**63}", f"{kind}-{'9' * 5000}",
        # int() reads digits of other scripts too.
        f"{kind}-１２",
    ):
        assert stored_id(kind, unknown) is None, unknown[:30]

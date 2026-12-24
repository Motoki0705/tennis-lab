"""Read the public IDs of matches, points and shots back to their database IDs."""

from __future__ import annotations

import re
from typing import Literal

_PUBLIC_ID = re.compile(r"([mps])-([1-9][0-9]{0,18})")


def stored_id(kind: Literal["m", "p", "s"], public_id: str) -> int | None:
    """Return the ID a PostgreSQL bigint can hold, or None for anything else."""
    match = _PUBLIC_ID.fullmatch(public_id)
    if match is None or match[1] != kind or (value := int(match[2])) >= 2**63:
        return None
    return value
